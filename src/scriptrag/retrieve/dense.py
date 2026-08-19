"""Dense retrieval over Cohere embeddings stored in LanceDB.

Deliberately the same shape as :mod:`scriptrag.retrieve.bm25` -- same protocol,
same filter object, same tie-breaking -- because the two are only comparable if
everything except the scoring differs.

Two points specific to the dense arm:

**The query is embedded as a query, not as a document.** Cohere v3 embeddings
are asymmetric. Embedding a query with ``search_document`` still returns a
perfectly good-looking vector and still retrieves plausible results; it is just
measurably worse, and nothing reports it. The input type is chosen inside the
embedder so a call site cannot get it wrong.

**Filtering over-fetches rather than pushing a predicate into the store.** The
filter semantics live in one place, :class:`~scriptrag.retrieve.base.ChunkFilter`,
and are therefore identical for both arms; expressing them a second time in
LanceDB's query language would risk the two drifting apart and quietly making
the comparison unfair. At two thousand chunks the over-fetch is a full scan and
costs milliseconds. At a scale where that stopped being true, the predicate
would need pushing down -- and the filter would then need testing on both paths.
"""

from __future__ import annotations

from typing import Any

from scriptrag.config import Config
from scriptrag.index.embed import BedrockCohereEmbedder, Embedder
from scriptrag.index.store import ChunkStore
from scriptrag.index.vectorstore import (
    LanceDBVectorStore,
    VectorStore,
    VectorStoreError,
    read_dense_meta,
)
from scriptrag.logging import get_logger, log_duration
from scriptrag.models import Chunk
from scriptrag.retrieve.base import ChunkFilter, Result

log = get_logger(__name__)


class DenseRetriever:
    """Nearest-neighbour retrieval over chunk embeddings."""

    name = "dense"

    def __init__(
        self, embedder: Embedder, store: VectorStore, chunks: list[Chunk]
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._chunks = {chunk.chunk_id: chunk for chunk in chunks}

    @classmethod
    def from_config(cls, config: Config) -> DenseRetriever:
        """Load the built vector index, refusing a stale or mismatched one."""
        chunk_store = ChunkStore(
            config.index.dir,
            chunks_filename=config.index.chunks_filename,
            meta_filename=config.index.meta_filename,
        )
        meta = chunk_store.read_meta()

        dense_meta = read_dense_meta(config.index.dir / config.index.dense_meta_filename)
        if dense_meta is None:
            msg = (
                f"no vector index in {config.index.dir}; "
                f"run `scriptrag index --dense` first"
            )
            raise VectorStoreError(msg)
        if not dense_meta.matches(
            fingerprint=meta.fingerprint,
            model_id=config.index.embed_model_id,
            dimensions=config.index.embed_dimensions,
        ):
            # Answering from vectors built for a different corpus or model is
            # worse than not answering: the results look entirely normal.
            msg = (
                f"vector index is stale: built from corpus {dense_meta.fingerprint} with "
                f"{dense_meta.model_id} ({dense_meta.dimensions}d), but the chunk record is "
                f"{meta.fingerprint} and config asks for {config.index.embed_model_id} "
                f"({config.index.embed_dimensions}d). Run `scriptrag index --dense --force`."
            )
            raise VectorStoreError(msg)

        if not dense_meta.complete:
            msg = (
                f"the vector index is incomplete: {dense_meta.n_vectors} of "
                f"{dense_meta.expected_vectors} chunks embedded. An interrupted run is "
                f"resumable -- re-run `scriptrag index --dense` to embed the remainder. "
                f"Retrieving from it now would silently omit part of the corpus."
            )
            raise VectorStoreError(msg)

        store = LanceDBVectorStore(
            config.index.dir / config.index.lancedb_dir_name,
            config.index.lancedb_table,
            config.index.embed_dimensions,
            metric=config.index.vector_metric,
        )
        embedder = BedrockCohereEmbedder(config.index, config.aws)
        return cls(embedder, store, chunk_store.read_chunks())

    def search(
        self, query: str, k: int = 10, filters: dict[str, Any] | None = None
    ) -> list[Result]:
        """Return the top ``k`` chunks nearest to ``query``."""
        chunk_filter = ChunkFilter.from_dict(filters)
        if not query.strip():
            return []

        with log_duration(
            log,
            "retrieve.search",
            retriever=self.name,
            k=k,
            query_chars=len(query),
            filters=chunk_filter.describe(),
        ) as span:
            vector = self._embedder.embed_query(query)
            # With a filter, fetch everything and narrow in Python; see the
            # module docstring for why the predicate is not pushed down.
            depth = self._store.count() if not chunk_filter.is_empty else k
            hits = self._store.search(vector, depth)

            scored = [
                (hit.score, chunk)
                for hit in hits
                if (chunk := self._chunks.get(hit.chunk_id)) is not None
                and (chunk_filter.is_empty or chunk_filter.matches(chunk))
            ]
            if len(scored) < len(hits) and chunk_filter.is_empty:
                # A vector whose chunk is missing from the record means the two
                # artefacts disagree; say so rather than silently returning less.
                log.warning(
                    "retrieve.orphan_vectors",
                    retriever=self.name,
                    missing=len(hits) - len(scored),
                )

            scored.sort(key=lambda pair: (-pair[0], pair[1].chunk_id))
            results = [
                Result(chunk=chunk, score=score, rank=rank, retriever=self.name)
                for rank, (score, chunk) in enumerate(scored[:k], start=1)
            ]
            span["n_candidates"] = len(scored)
            span["n_results"] = len(results)
            span["top_score"] = round(results[0].score, 4) if results else 0.0

        return results
