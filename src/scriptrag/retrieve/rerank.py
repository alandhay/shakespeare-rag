"""Reranking with Cohere Rerank on Bedrock.

A reranker is a cross-encoder: it reads the query and one passage *together*
and scores their relevance directly, where BM25 and the dense arm each encode
the two separately and compare. That is far more accurate and far more
expensive, which is why it runs over tens of candidates rather than thousands.

The consequence shapes everything here: **a reranker cannot recover a chunk
that was never retrieved.** Its ceiling is whatever its candidate pool contains.
That is why it wraps a retriever rather than replacing one, and why the pool it
wraps by default is the hybrid arm -- which on this corpus finds something
relevant for 12 of 13 golden queries, against 10 for either arm alone.

Two smaller decisions:

**Chunks are reranked verbatim by default.** Prefixing play and act might give
the model context a bare chunk lacks, but it means the reranker judging text
the index never contained, so its score is less comparable with the arms it is
measured against. It is available behind ``rerank_include_metadata`` because it
is a plausible fix for the model preferring surface word overlap -- and because
a hypothesis worth stating is worth being able to measure.

**The reranker's score replaces the retriever's, and is not comparable to it.**
Cohere returns a relevance probability in ``[0, 1]``; a BM25 score of 18 and a
rerank score of 0.9 mean different things and must never be mixed.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from scriptrag.bedrock import BedrockError, invoke_with_retry, make_runtime_client
from scriptrag.config import AWSConfig, Config, RetrievalConfig
from scriptrag.logging import get_logger, log_duration
from scriptrag.retrieve.base import Result, Retriever

if TYPE_CHECKING:  # pragma: no cover - typing only
    from mypy_boto3_bedrock_runtime.client import BedrockRuntimeClient

log = get_logger(__name__)


class RerankError(BedrockError):
    """Raised when reranking fails in a way retrying will not fix."""


@runtime_checkable
class Reranker(Protocol):
    """Scores how well each document answers a query."""

    @property
    def model_id(self) -> str: ...

    def rerank(self, query: str, documents: Sequence[str]) -> list[tuple[int, float]]:
        """Return ``(original_index, relevance_score)`` pairs, best first."""
        ...


class BedrockCohereReranker:
    """Cohere Rerank via ``bedrock-runtime.invoke_model``."""

    def __init__(self, retrieval: RetrievalConfig, aws: AWSConfig) -> None:
        self._config = retrieval
        self._aws = aws
        self._client: BedrockRuntimeClient | None = None
        #: Bumped per successful call, so a caller can report what was spent.
        self.calls = 0

    @property
    def model_id(self) -> str:
        return self._config.rerank_model_id

    @property
    def client(self) -> BedrockRuntimeClient:
        """Created lazily, so importing this module never touches AWS."""
        if self._client is None:
            self._client = make_runtime_client(self._aws)
        return self._client

    def rerank(self, query: str, documents: Sequence[str]) -> list[tuple[int, float]]:
        if not documents:
            return []

        try:
            payload = invoke_with_retry(
                self.client,
                model_id=self.model_id,
                body={
                    # api_version 2 is what the Bedrock endpoint expects for
                    # Cohere rerank; omitting it is rejected as malformed.
                    "api_version": 2,
                    "query": query,
                    "documents": list(documents),
                    "top_n": len(documents),
                },
                max_retries=self._config.rerank_max_retries,
                base_backoff_seconds=self._config.rerank_base_backoff_seconds,
                max_backoff_seconds=self._config.rerank_max_backoff_seconds,
                event="rerank.invoke",
                n_documents=len(documents),
            )
        except BedrockError as exc:
            raise RerankError(str(exc)) from exc

        return self._scores_from(payload, expected=len(documents))

    def _scores_from(self, payload: dict[str, Any], *, expected: int) -> list[tuple[int, float]]:
        raw = payload.get("results")
        if not isinstance(raw, list):
            msg = f"unexpected rerank response shape: keys={sorted(payload)}"
            raise RerankError(msg)

        scored: list[tuple[int, float]] = []
        for item in raw:
            index = int(item["index"])
            if not 0 <= index < expected:
                # An out-of-range index would silently attach a score to the
                # wrong chunk, which is indistinguishable from a bad ranking.
                msg = f"rerank returned index {index} for {expected} documents"
                raise RerankError(msg)
            scored.append((index, float(item["relevance_score"])))

        self.calls += 1
        return scored


class RerankedRetriever:
    """Wraps any retriever and reorders its top-N with a cross-encoder."""

    def __init__(
        self,
        inner: Retriever,
        reranker: Reranker,
        *,
        top_n: int = 20,
        name: str | None = None,
        include_metadata: bool = False,
    ) -> None:
        self._inner = inner
        self._reranker = reranker
        self._top_n = top_n
        self._name = name or f"reranked-{inner.name}"
        self._include_metadata = include_metadata

    @property
    def name(self) -> str:
        return self._name

    @classmethod
    def from_config(
        cls, config: Config, inner: Retriever, *, name: str | None = None
    ) -> RerankedRetriever:
        return cls(
            inner,
            BedrockCohereReranker(config.retrieval, config.aws),
            top_n=config.retrieval.rerank_top_n,
            name=name,
            include_metadata=config.retrieval.rerank_include_metadata,
        )

    def _document(self, result: Result) -> str:
        """The text handed to the reranker for one candidate.

        Verbatim by default. With ``include_metadata`` the play and act are
        prepended, which gives the cross-encoder context a bare chunk lacks --
        at the cost of scoring text the index never held.
        """
        if not self._include_metadata:
            return result.chunk.text
        chunk = result.chunk
        heading = " | ".join(
            part for part in (chunk.play, chunk.act, chunk.scene, chunk.location) if part
        )
        return f"{heading}\n\n{chunk.text}"

    def search(
        self, query: str, k: int = 10, filters: dict[str, Any] | None = None
    ) -> list[Result]:
        """Retrieve a pool, rerank it, and return the top ``k``."""
        # The pool is deliberately deeper than k: reranking ten candidates can
        # only reorder ten, and the answer is often not among them.
        depth = max(k, self._top_n)

        with log_duration(
            log,
            "retrieve.search",
            retriever=self.name,
            k=k,
            top_n=depth,
            inner=self._inner.name,
            query_chars=len(query),
        ) as span:
            candidates = self._inner.search(query, k=depth, filters=filters)
            span["n_candidates"] = len(candidates)
            if not candidates:
                span["n_results"] = 0
                return []

            documents = [self._document(c) for c in candidates]
            scored = self._reranker.rerank(query, documents)
            # Sorted here rather than trusted from the response: the ordering
            # is the entire product of this class, and chunk_id breaks ties so
            # a run is reproducible.
            ordered = sorted(scored, key=lambda pair: (-pair[1], candidates[pair[0]].chunk_id))

            results = [
                Result(
                    chunk=candidates[index].chunk,
                    score=score,
                    rank=rank,
                    retriever=self.name,
                    # Where this chunk sat before reranking, so the report can
                    # show what the reranker actually changed.
                    component_ranks=((self._inner.name, candidates[index].rank),),
                )
                for rank, (index, score) in enumerate(ordered[:k], start=1)
            ]
            span["n_results"] = len(results)
            span["top_score"] = round(results[0].score, 4) if results else 0.0
            span["moved_to_top"] = candidates[ordered[0][0]].rank if ordered else 0

        return results
