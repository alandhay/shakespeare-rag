"""Running every retrieval configuration over the golden set.

The harness exists so that the four configurations are compared *on identical
terms*: same queries, same relevance judgements, same depth, same machine, same
run. Anything that differs between them must be the retriever itself, or the
comparison means nothing.

Three details make that true rather than merely intended:

**One retrieval per query, metrics computed from it at every depth.** Issuing a
separate search for k=1, k=5 and k=10 would let a non-deterministic retriever
disagree with itself between depths. The harness retrieves once to the deepest
k required and slices.

**Latency is a median of repeats.** A single timing is mostly noise on a laptop;
one scheduler hiccup would otherwise become the p95 of the whole run. Repeats
are configurable and recorded.

**Provenance is captured, not assumed.** The index fingerprint, the chunking and
retrieval settings, the seed and the golden-set path all go into the result
file, so a number can always be traced back to what produced it.
"""

from __future__ import annotations

import platform
import random
import sys
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from scriptrag import __version__
from scriptrag.config import Config
from scriptrag.eval.golden import GoldenQuery
from scriptrag.eval.metrics import (
    mean,
    ndcg_at_k,
    percentile,
    recall_at_k,
    reciprocal_rank,
    success_at_k,
)
from scriptrag.logging import get_logger, log_duration
from scriptrag.retrieve import Retriever

log = get_logger(__name__)

SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class QueryOutcome:
    """What one configuration did on one golden query."""

    query_id: str
    query: str
    query_type: str
    retriever: str
    retrieved_chunk_ids: tuple[str, ...]
    relevant_chunk_ids: tuple[str, ...]
    latency_ms: float
    metrics: dict[str, float]

    @property
    def first_relevant_rank(self) -> int | None:
        """Where the first correct answer landed, or ``None`` if nowhere."""
        relevant = set(self.relevant_chunk_ids)
        for rank, chunk_id in enumerate(self.retrieved_chunk_ids, start=1):
            if chunk_id in relevant:
                return rank
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "query": self.query,
            "query_type": self.query_type,
            "retriever": self.retriever,
            "latency_ms": round(self.latency_ms, 3),
            "first_relevant_rank": self.first_relevant_rank,
            "metrics": {name: round(value, 6) for name, value in self.metrics.items()},
            "relevant_chunk_ids": list(self.relevant_chunk_ids),
            "retrieved_chunk_ids": list(self.retrieved_chunk_ids),
        }


@dataclass(frozen=True, slots=True)
class Aggregate:
    """Averaged metrics over a set of query outcomes."""

    label: str
    n_queries: int
    metrics: dict[str, float]
    latency_p50_ms: float
    latency_p95_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "n_queries": self.n_queries,
            "metrics": {name: round(value, 6) for name, value in self.metrics.items()},
            "latency_p50_ms": round(self.latency_p50_ms, 3),
            "latency_p95_ms": round(self.latency_p95_ms, 3),
        }


@dataclass(slots=True)
class ConfigurationResult:
    """Everything one retrieval configuration produced."""

    retriever: str
    outcomes: list[QueryOutcome] = field(default_factory=list)
    overall: Aggregate | None = None
    by_type: dict[str, Aggregate] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "retriever": self.retriever,
            "overall": self.overall.to_dict() if self.overall else None,
            "by_query_type": {k: v.to_dict() for k, v in self.by_type.items()},
            "queries": [outcome.to_dict() for outcome in self.outcomes],
        }


@dataclass(slots=True)
class EvalRun:
    """One complete evaluation: provenance plus every configuration's results."""

    run_id: str
    provenance: dict[str, Any]
    results: list[ConfigurationResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "provenance": self.provenance,
            "configurations": [result.to_dict() for result in self.results],
        }


def metric_names(k_values: tuple[int, ...], ndcg_k: int) -> list[str]:
    """The metric column order, used by both the JSON and the markdown table."""
    names = [f"recall@{k}" for k in k_values]
    names += [f"success@{k}" for k in k_values]
    names += ["mrr", f"ndcg@{ndcg_k}"]
    return names


class EvalHarness:
    """Runs configurations over a golden set and aggregates the results."""

    def __init__(
        self,
        config: Config,
        retrievers: dict[str, Retriever],
        golden: list[GoldenQuery],
        *,
        index_fingerprint: str,
        golden_path: str,
    ) -> None:
        if not retrievers:
            msg = "no retrieval configurations to evaluate"
            raise ValueError(msg)
        if not golden:
            msg = "the golden set is empty; add queries with `scriptrag golden add`"
            raise ValueError(msg)
        self._config = config
        self._retrievers = retrievers
        self._golden = golden
        self._fingerprint = index_fingerprint
        self._golden_path = golden_path

    def run(self) -> EvalRun:
        """Evaluate every configuration and return the complete run."""
        eval_config = self._config.eval
        # Seeded even though nothing here samples: if a future configuration
        # introduces randomness, the run stays reproducible without anyone
        # having to remember to add this.
        random.seed(eval_config.seed)

        depth = max((*eval_config.k_values, eval_config.ndcg_k))
        started = datetime.now(UTC)
        run_id = f"{started:%Y%m%dT%H%M%SZ}-{self._fingerprint}"

        run = EvalRun(
            run_id=run_id,
            provenance=self._provenance(started, depth),
        )

        for name, retriever in self._retrievers.items():
            with log_duration(log, "eval.configuration", retriever=name) as span:
                result = self._evaluate(name, retriever, depth)
                span["n_queries"] = len(result.outcomes)
                if result.overall:
                    span["mrr"] = round(result.overall.metrics.get("mrr", 0.0), 4)
            run.results.append(result)

        return run

    def _evaluate(self, name: str, retriever: Retriever, depth: int) -> ConfigurationResult:
        result = ConfigurationResult(retriever=name)
        repeats = max(1, self._config.eval.latency_repeats)

        for query in self._golden:
            timings: list[float] = []
            retrieved: tuple[str, ...] = ()
            for _ in range(repeats):
                start = time.perf_counter()
                results = retriever.search(query.query, k=depth, filters=query.filters or None)
                timings.append((time.perf_counter() - start) * 1000.0)
                retrieved = tuple(r.chunk_id for r in results)

            result.outcomes.append(
                QueryOutcome(
                    query_id=query.query_id,
                    query=query.query,
                    query_type=query.query_type.value,
                    retriever=name,
                    retrieved_chunk_ids=retrieved,
                    relevant_chunk_ids=query.relevant_chunk_ids,
                    # Median of repeats, not the mean: one slow run should not
                    # drag the recorded latency with it.
                    latency_ms=percentile(timings, 50.0),
                    metrics=self._metrics(retrieved, query.relevant_chunk_ids),
                )
            )

        result.overall = self._aggregate("overall", result.outcomes)
        for query_type in sorted({o.query_type for o in result.outcomes}):
            subset = [o for o in result.outcomes if o.query_type == query_type]
            result.by_type[query_type] = self._aggregate(query_type, subset)
        return result

    def _metrics(self, retrieved: tuple[str, ...], relevant: tuple[str, ...]) -> dict[str, float]:
        eval_config = self._config.eval
        metrics = {f"recall@{k}": recall_at_k(retrieved, relevant, k) for k in eval_config.k_values}
        metrics |= {
            f"success@{k}": success_at_k(retrieved, relevant, k) for k in eval_config.k_values
        }
        metrics["mrr"] = reciprocal_rank(retrieved, relevant)
        metrics[f"ndcg@{eval_config.ndcg_k}"] = ndcg_at_k(retrieved, relevant, eval_config.ndcg_k)
        return metrics

    def _aggregate(self, label: str, outcomes: list[QueryOutcome]) -> Aggregate:
        names = metric_names(self._config.eval.k_values, self._config.eval.ndcg_k)
        latencies = [o.latency_ms for o in outcomes]
        return Aggregate(
            label=label,
            n_queries=len(outcomes),
            metrics={name: mean([o.metrics[name] for o in outcomes]) for name in names},
            latency_p50_ms=percentile(latencies, 50.0),
            latency_p95_ms=percentile(latencies, 95.0),
        )

    def _provenance(self, started: datetime, depth: int) -> dict[str, Any]:
        eval_config = self._config.eval
        return {
            "started_at": started.isoformat(),
            "scriptrag_version": __version__,
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "index_fingerprint": self._fingerprint,
            "golden_path": self._golden_path,
            "n_golden_queries": len(self._golden),
            "retrieval_depth": depth,
            "seed": eval_config.seed,
            "latency_repeats": eval_config.latency_repeats,
            "configurations": sorted(self._retrievers),
            "chunking": self._config.chunking.model_dump(mode="json"),
            "retrieval": self._config.retrieval.model_dump(mode="json"),
            "index": {
                "bm25_k1": self._config.index.bm25_k1,
                "bm25_b": self._config.index.bm25_b,
                "embed_model_id": self._config.index.embed_model_id,
            },
        }
