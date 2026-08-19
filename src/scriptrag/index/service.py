"""Orchestrates ingest -> chunk -> chunk record -> BM25 index.

Indexing is **idempotent**: the corpus fingerprint is compared against what the
existing index was built from, and an unchanged corpus is left alone. That is
cheap insurance now, when a BM25 rebuild costs a second, and necessary later,
when rebuilding means paying Bedrock to re-embed two thousand chunks.

``--force`` overrides the check. Nothing here is destructive without it: a
failed build leaves the previous index in place, because the chunk record and
the BM25 file are only written once their inputs are known good.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from scriptrag.chunk import Chunker
from scriptrag.chunk.chunker import estimate_tokens
from scriptrag.config import Config
from scriptrag.index.bm25 import BM25Index
from scriptrag.index.embed import BedrockCohereEmbedder, Embedder, batched
from scriptrag.index.store import ChunkStore, IndexMeta, fingerprint_chunks
from scriptrag.index.vectorstore import (
    LanceDBVectorStore,
    VectorRecord,
    VectorStore,
    read_dense_meta,
    write_dense_meta,
)
from scriptrag.ingest import IngestService
from scriptrag.logging import get_logger, log_duration
from scriptrag.models import Chunk, ChunkReport

log = get_logger(__name__)


@dataclass(slots=True)
class DenseResult:
    """Outcome of the embedding pass, which is the part that costs money."""

    #: Chunks that already had a vector and were therefore not re-embedded.
    already_embedded: int = 0
    embedded: int = 0
    api_calls: int = 0
    estimated_tokens: int = 0
    #: Longest pending chunk, so a per-text limit can be checked before paying.
    longest_chunk_chars: int = 0
    total_vectors: int = 0
    dry_run: bool = False
    skipped_reason: str | None = None


@dataclass(slots=True)
class IndexResult:
    """Outcome of one indexing run."""

    fingerprint: str
    n_chunks: int
    rebuilt: bool
    meta: IndexMeta | None = None
    chunk_report: ChunkReport = field(default_factory=ChunkReport)
    #: Set when the build was skipped, explaining why.
    skipped_reason: str | None = None
    dense: DenseResult | None = None


class IndexService:
    """Builds every index the retrievers read."""

    def __init__(self, config: Config) -> None:
        self._config = config
        self._store = ChunkStore(
            config.index.dir,
            chunks_filename=config.index.chunks_filename,
            meta_filename=config.index.meta_filename,
        )

    @property
    def store(self) -> ChunkStore:
        return self._store

    def build(
        self,
        *,
        force: bool = False,
        dense: bool = False,
        dry_run: bool = False,
        embedder: Embedder | None = None,
        store: VectorStore | None = None,
    ) -> IndexResult:
        """Ingest, chunk and index. Returns what happened, including a skip.

        ``dense`` is opt-in because it is the only step that costs money;
        an accidental rebuild should never be able to spend anything.
        """
        with log_duration(log, "index.build", force=force, dense=dense) as span:
            documents = IngestService.from_config(self._config).run().documents
            chunk_report = Chunker(self._config.chunking).run(documents)
            chunks = chunk_report.chunks

            if not chunks:
                msg = "chunking produced no chunks; nothing to index"
                raise ValueError(msg)

            fingerprint = fingerprint_chunks(chunks, self._config.chunking)
            span["fingerprint"] = fingerprint
            span["n_chunks"] = len(chunks)

            if not force and (reason := self._up_to_date(fingerprint)) is not None:
                span["rebuilt"] = False
                log.info("index.skipped", reason=reason, fingerprint=fingerprint)
                # The lexical index being current says nothing about the vector
                # index, which may still have chunks left to embed.
                dense_result = (
                    self.build_dense(
                        chunks, fingerprint, dry_run=dry_run, embedder=embedder, store=store
                    )
                    if dense
                    else None
                )
                return IndexResult(
                    fingerprint=fingerprint,
                    n_chunks=len(chunks),
                    rebuilt=False,
                    meta=self._record_indexes(chunks, dense_result, dry_run=dry_run),
                    chunk_report=chunk_report,
                    skipped_reason=reason,
                    dense=dense_result,
                )

            bm25 = BM25Index.build(
                chunks,
                fingerprint=fingerprint,
                k1=self._config.index.bm25_k1,
                b=self._config.index.bm25_b,
            )
            # Chunk record first: the BM25 file is only ever written once the
            # record it refers to is safely on disk.
            meta = self._store.write(
                chunks, chunking=self._config.chunking, indexes=["bm25"]
            )
            bm25.save(self._config.index.dir / self._config.index.bm25_filename)
            span["rebuilt"] = True

        dense_result = (
            self.build_dense(
                chunks,
                fingerprint,
                force=force,
                dry_run=dry_run,
                embedder=embedder,
                store=store,
            )
            if dense
            else None
        )
        meta = self._record_indexes(chunks, dense_result, dry_run=dry_run, current=meta)

        return IndexResult(
            fingerprint=fingerprint,
            n_chunks=len(chunks),
            rebuilt=True,
            meta=meta,
            chunk_report=chunk_report,
            dense=dense_result,
        )

    def build_dense(
        self,
        chunks: list[Chunk],
        fingerprint: str,
        *,
        force: bool = False,
        dry_run: bool = False,
        embedder: Embedder | None = None,
        store: VectorStore | None = None,
    ) -> DenseResult:
        """Embed chunks and store their vectors. Resumable and idempotent.

        This is the only operation in the system that costs money, so it is
        built to never spend more than it must:

        * a corpus whose fingerprint already matches is skipped entirely;
        * within a build, only chunks that are *not already embedded* are sent,
          so a crash costs the batches in flight rather than the corpus;
        * vectors are written after every batch, which is what makes the
          previous point true;
        * ``dry_run`` reports exactly what would be sent without sending it.

        A fingerprint or model change drops the table rather than adding to it.
        Mixing vectors from two models in one index would produce results that
        look entirely normal and are quietly meaningless.
        """
        index_config = self._config.index
        meta_path = index_config.dir / index_config.dense_meta_filename
        store = store or LanceDBVectorStore(
            index_config.dir / index_config.lancedb_dir_name,
            index_config.lancedb_table,
            index_config.embed_dimensions,
            metric=index_config.vector_metric,
        )
        embedder = embedder or BedrockCohereEmbedder(index_config, self._config.aws)

        existing = read_dense_meta(meta_path)
        compatible = existing is not None and existing.matches(
            fingerprint=fingerprint,
            model_id=embedder.model_id,
            dimensions=embedder.dimensions,
        )
        if force or not compatible:
            if existing is not None and not compatible:
                log.warning(
                    "index.dense_incompatible",
                    reason="corpus or model changed",
                    was=f"{existing.fingerprint}/{existing.model_id}",
                    now=f"{fingerprint}/{embedder.model_id}",
                )
            store.drop()

        already = store.chunk_ids()
        pending = [chunk for chunk in chunks if chunk.chunk_id not in already]
        estimated = sum(
            estimate_tokens(chunk.text, self._config.chunking.chars_per_token)
            for chunk in pending
        )

        longest = max((len(chunk.text) for chunk in pending), default=0)
        result = DenseResult(
            already_embedded=len(chunks) - len(pending),
            estimated_tokens=estimated,
            longest_chunk_chars=longest,
            dry_run=dry_run,
            total_vectors=store.count(),
        )

        # Bedrock validates per-text length *before* the model sees it, so a
        # chunk that is too long fails the whole batch with a schema error --
        # after the earlier batches have already been paid for. Checking here
        # means --dry-run catches it for free.
        ceiling = index_config.embed_max_chars_per_text
        if ceiling and longest > ceiling:
            over = [c.chunk_id for c in pending if len(c.text) > ceiling]
            msg = (
                f"{len(over)} chunk(s) exceed the {ceiling}-character per-text limit of "
                f"{embedder.model_id} (longest {longest}), e.g. {over[0]!r}. "
                f"Use a model without that limit, or lower chunking.max_tokens "
                f"-- note that re-chunking changes every chunk id."
            )
            raise ValueError(msg)

        if not pending:
            result.skipped_reason = f"all {len(chunks)} chunks already embedded"
            log.info("index.dense_skipped", reason=result.skipped_reason)
            if not dry_run and (existing is None or not existing.complete):
                # A previous run embedded everything but was killed before it
                # could say so; finish the bookkeeping rather than re-embed.
                write_dense_meta(
                    meta_path,
                    fingerprint=fingerprint,
                    model_id=embedder.model_id,
                    dimensions=embedder.dimensions,
                    metric=index_config.vector_metric,
                    n_vectors=store.count(),
                    expected_vectors=len(chunks),
                    complete=True,
                )
            return result

        if dry_run:
            log.info(
                "index.dense_dry_run",
                pending=len(pending),
                estimated_tokens=estimated,
                model=embedder.model_id,
            )
            return result

        # Claim the index *before* spending anything. Without this marker an
        # interrupted run leaves no record that the corpus and model match, so
        # the next run drops every vector already paid for and starts again.
        write_dense_meta(
            meta_path,
            fingerprint=fingerprint,
            model_id=embedder.model_id,
            dimensions=embedder.dimensions,
            metric=index_config.vector_metric,
            n_vectors=store.count(),
            expected_vectors=len(chunks),
            complete=False,
        )

        with log_duration(
            log, "index.dense_build", pending=len(pending), model=embedder.model_id
        ) as span:
            by_id = {chunk.chunk_id: chunk for chunk in pending}
            for batch_ids in batched(
                [chunk.chunk_id for chunk in pending], index_config.embed_batch_size
            ):
                vectors = embedder.embed_documents([by_id[cid].text for cid in batch_ids])
                # Persist per batch: this is what makes a crash cost one batch.
                store.upsert(
                    [
                        VectorRecord(chunk_id=cid, vector=vector)
                        for cid, vector in zip(batch_ids, vectors, strict=True)
                    ]
                )
                result.embedded += len(batch_ids)
                log.info(
                    "index.dense_progress",
                    embedded=result.embedded,
                    pending=len(pending),
                    percent=round(100.0 * result.embedded / len(pending), 1),
                )
            span["embedded"] = result.embedded

        result.api_calls = getattr(embedder, "calls", 0)
        result.total_vectors = store.count()
        write_dense_meta(
            meta_path,
            fingerprint=fingerprint,
            model_id=embedder.model_id,
            dimensions=embedder.dimensions,
            metric=index_config.vector_metric,
            n_vectors=result.total_vectors,
            expected_vectors=len(chunks),
            complete=True,
        )
        return result

    def _record_indexes(
        self,
        chunks: list[Chunk],
        dense_result: DenseResult | None,
        *,
        dry_run: bool,
        current: IndexMeta | None = None,
    ) -> IndexMeta:
        """Keep the chunk record's index list honest about what exists.

        Written after the fact rather than up front: an index should only be
        advertised once it is actually on disk, whichever path the build took.
        """
        existing = current or self._store.read_meta()
        wanted = ["bm25"]
        if dense_result is not None and not dry_run and not dense_result.dry_run:
            wanted.append("dense")
        if sorted(existing.indexes) == sorted(wanted):
            return existing
        return self._store.write(chunks, chunking=self._config.chunking, indexes=wanted)

    def _up_to_date(self, fingerprint: str) -> str | None:
        """Return a reason to skip the build, or ``None`` to go ahead."""
        if not self._store.exists():
            return None
        if not (self._config.index.dir / self._config.index.bm25_filename).is_file():
            return None
        try:
            meta = self._store.read_meta()
        except (OSError, ValueError, KeyError):
            # An unreadable index is a reason to rebuild, not to fail.
            return None
        if meta.fingerprint != fingerprint:
            return None
        return f"corpus unchanged (fingerprint {fingerprint})"
