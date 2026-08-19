"""Lexical retrieval over the BM25 index.

Two decisions here shape what the evaluation will measure, so both are stated
rather than left implicit.

**Filtering happens after scoring, not before.** BM25's IDF term depends on how
many documents contain each word across the whole corpus. Fitting a fresh model
over a filtered subset would change every score -- a word common in Hamlet but
rare in Shakespeare would suddenly look unremarkable. Scoring against the full
corpus and then discarding non-matching chunks keeps a term's rarity a property
of the corpus rather than of whatever filter the user happened to type, and
yields the same top-k ordering as filtering first would with global statistics.

**Candidacy is decided by term overlap, not by score.** It is tempting to treat
a zero score as "no match" and drop it, but ``BM25Okapi``'s classic IDF,
``log((N - n + 0.5) / (n + 0.5))``, is *exactly zero* for a term occurring in
half the corpus. A chunk containing every word of the query can therefore score
zero, and filtering on ``score > 0`` would silently discard it -- a single-term
query on a mid-frequency word would return nothing at all. So a chunk is a
candidate when it shares a term with the query, and the score only orders the
candidates. Chunks sharing no term are still never returned: padding the list
to ``k`` would make "found nothing" indistinguishable from "found something
weak", in both directions.
"""

from __future__ import annotations

from typing import Any

from scriptrag.config import Config
from scriptrag.index.bm25 import BM25Index
from scriptrag.index.store import ChunkStore
from scriptrag.logging import get_logger, log_duration
from scriptrag.models import Chunk
from scriptrag.retrieve.base import ChunkFilter, Result

log = get_logger(__name__)


class BM25Retriever:
    """Okapi BM25 over chunk text."""

    name = "bm25"

    def __init__(self, index: BM25Index, chunks: list[Chunk]) -> None:
        by_id = {chunk.chunk_id: chunk for chunk in chunks}
        missing = [cid for cid in index.chunk_ids if cid not in by_id]
        if missing:
            # The index stores row order as chunk ids precisely so this can be
            # checked. Without it, a mismatch would attribute every score to
            # the wrong passage and nothing would raise.
            msg = (
                f"{len(missing)} chunk id(s) in the BM25 index are absent from the "
                f"chunk record, e.g. {missing[0]!r}; rebuild the index"
            )
            raise ValueError(msg)
        self._index = index
        self._chunks = [by_id[cid] for cid in index.chunk_ids]

    @classmethod
    def from_config(cls, config: Config) -> BM25Retriever:
        """Load the built index from disk."""
        store = ChunkStore(
            config.index.dir,
            chunks_filename=config.index.chunks_filename,
            meta_filename=config.index.meta_filename,
        )
        meta = store.read_meta()
        index = BM25Index.load(
            config.index.dir / config.index.bm25_filename,
            expected_fingerprint=meta.fingerprint,
        )
        return cls(index, store.read_chunks())

    @property
    def fingerprint(self) -> str:
        return self._index.fingerprint

    @property
    def chunks(self) -> list[Chunk]:
        """The chunk record, in index order. Shared with the hybrid arm."""
        return list(self._chunks)

    def search(
        self, query: str, k: int = 10, filters: dict[str, Any] | None = None
    ) -> list[Result]:
        """Return the top ``k`` chunks for ``query``, honouring ``filters``."""
        chunk_filter = ChunkFilter.from_dict(filters)

        with log_duration(
            log,
            "retrieve.search",
            retriever=self.name,
            k=k,
            query_chars=len(query),
            filters=chunk_filter.describe(),
        ) as span:
            scores = self._index.scores(query)
            matched = self._index.matches(query)

            scored = [
                (score, chunk)
                for score, chunk, is_match in zip(scores, self._chunks, matched, strict=True)
                if is_match and (chunk_filter.is_empty or chunk_filter.matches(chunk))
            ]
            # Ties are common at the low end and would otherwise order by
            # whatever the sort happened to do; chunk_id makes runs repeatable.
            scored.sort(key=lambda pair: (-pair[0], pair[1].chunk_id))

            results = [
                Result(chunk=chunk, score=score, rank=rank, retriever=self.name)
                for rank, (score, chunk) in enumerate(scored[:k], start=1)
            ]
            span["n_candidates"] = len(scored)
            span["n_results"] = len(results)
            span["top_score"] = round(results[0].score, 4) if results else 0.0

        return results
