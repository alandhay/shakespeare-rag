"""Hybrid retrieval: BM25 and dense, fused by reciprocal rank.

Built because the two arms fail in different places. On the golden set, BM25
misses three semantic queries outright that the dense arm answers at rank 1,
and the dense arm misses two lexical queries outright that BM25 answers at
rank 1. Only one query defeats both. Fusion exists to collect the union.

**Each arm is searched deeper than ``k``.** A chunk the dense arm ranks 30th
and BM25 ranks 2nd should be able to surface, and it cannot if each arm is only
asked for ten. ``retrieval.fusion_candidate_k`` governs that depth; it is the
main knob that separates hybrid from an expensive way of running BM25.

**Filters are applied by each arm, not after fusion.** Filtering afterwards
would let non-matching chunks consume candidate slots and silently shrink the
pool the fusion draws on.

**One arm failing fails the search.** A hybrid that quietly degrades to BM25
when Bedrock is unavailable would produce results labelled ``hybrid`` that are
nothing of the sort -- and in an evaluation that is worse than an error,
because the number still looks plausible.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from scriptrag.config import Config
from scriptrag.logging import get_logger, log_duration
from scriptrag.models import Chunk
from scriptrag.retrieve.base import ChunkFilter, Result, Retriever
from scriptrag.retrieve.bm25 import BM25Retriever
from scriptrag.retrieve.dense import DenseRetriever
from scriptrag.retrieve.fusion import reciprocal_rank_fusion

log = get_logger(__name__)


class HybridRetriever:
    """Reciprocal rank fusion over two or more retrieval configurations."""

    name = "hybrid"

    def __init__(
        self,
        arms: Mapping[str, Retriever],
        chunks: list[Chunk],
        *,
        candidate_k: int = 50,
        rrf_k: float = 60.0,
        weights: Mapping[str, float] | None = None,
    ) -> None:
        # Mapping rather than dict: this never mutates the arms, and an
        # invariant dict would reject a caller's dict of a concrete retriever.
        if not arms:
            msg = "hybrid retrieval needs at least one arm"
            raise ValueError(msg)
        self._arms = dict(arms)
        self._chunks = {chunk.chunk_id: chunk for chunk in chunks}
        self._candidate_k = candidate_k
        self._rrf_k = rrf_k
        self._weights = dict(weights or {})

    @classmethod
    def from_config(cls, config: Config) -> HybridRetriever:
        """Build the standard BM25 + dense hybrid from config."""
        bm25 = BM25Retriever.from_config(config)
        dense = DenseRetriever.from_config(config)
        return cls(
            {"bm25": bm25, "dense": dense},
            bm25.chunks,
            candidate_k=config.retrieval.fusion_candidate_k,
            rrf_k=config.retrieval.rrf_k,
            weights={
                "bm25": config.retrieval.rrf_weight_bm25,
                "dense": config.retrieval.rrf_weight_dense,
            },
        )

    def search(
        self, query: str, k: int = 10, filters: dict[str, Any] | None = None
    ) -> list[Result]:
        """Retrieve from every arm, fuse, and return the top ``k``."""
        # Parsed once here so a bad filter key fails before any arm is called,
        # rather than once per arm with the same message.
        chunk_filter = ChunkFilter.from_dict(filters)
        depth = max(k, self._candidate_k)

        with log_duration(
            log,
            "retrieve.search",
            retriever=self.name,
            k=k,
            candidate_k=depth,
            query_chars=len(query),
            filters=chunk_filter.describe(),
        ) as span:
            per_arm = {
                name: arm.search(query, k=depth, filters=filters)
                for name, arm in self._arms.items()
            }
            for name, results in per_arm.items():
                span[f"n_{name}"] = len(results)

            fused = reciprocal_rank_fusion(
                per_arm, k=self._rrf_k, weights=self._weights
            )

            fused_results: list[Result] = []
            for rank, item in enumerate(fused[:k], start=1):
                chunk = self._chunks.get(item.chunk_id)
                if chunk is None:  # pragma: no cover - guarded by construction
                    continue
                fused_results.append(
                    Result(
                        chunk=chunk,
                        score=item.score,
                        rank=rank,
                        retriever=self.name,
                        component_ranks=item.component_ranks,
                    )
                )

            span["n_candidates"] = len(fused)
            span["n_results"] = len(fused_results)
            # How much the fusion actually had to work with: candidates found
            # by only one arm are where hybrid earns its latency.
            span["single_arm_candidates"] = sum(
                1 for item in fused if len(item.component_ranks) == 1
            )

        return fused_results
