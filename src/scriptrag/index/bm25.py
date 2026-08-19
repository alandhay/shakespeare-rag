"""BM25 index over chunk text.

Thin by design: ``rank_bm25`` does the scoring, this module owns the analysis
chain, the on-disk format, and the mapping from row position back to chunk id.

The fitted model is pickled alongside the chunk-id order it was built from.
Storing that order matters -- ``BM25Okapi.get_scores`` returns a bare array
indexed by row, and a mismatch between that array and the chunk list would
attribute every score to the wrong passage without raising anything. The
fingerprint is stored too, so loading an index built from different chunks
fails loudly instead of silently answering from a stale corpus.

The per-chunk **term sets** are stored as well, and they are not redundant with
the scores. ``BM25Okapi`` uses the classic IDF, ``log((N - n + 0.5) / (n +
0.5))``, which is *exactly zero* for a term occurring in half the corpus and
negative beyond that. A chunk can therefore genuinely contain every word of the
query and still score zero. Deciding what was matched from the score alone
would silently drop those chunks; term sets let "contains a query term" and
"scores well on it" stay separate questions, which is the honest split.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

from rank_bm25 import BM25Okapi

from scriptrag.index.store import IndexNotBuiltError
from scriptrag.index.tokenize import tokenize
from scriptrag.logging import get_logger, log_duration
from scriptrag.models import Chunk

log = get_logger(__name__)

#: Bumped whenever the pickled payload's shape changes, so a stale file is
#: rejected rather than unpickled into the wrong structure.
PAYLOAD_VERSION = 2


class IndexStaleError(RuntimeError):
    """Raised when an index was built from a different corpus than is loaded."""


@dataclass(slots=True)
class BM25Index:
    """A fitted BM25 model plus the chunk order it was fitted on."""

    model: BM25Okapi
    chunk_ids: list[str]
    fingerprint: str
    #: Unique terms per chunk, in ``chunk_ids`` order. See the module docstring
    #: for why scores alone cannot tell us what matched.
    doc_terms: list[frozenset[str]]

    @classmethod
    def build(
        cls,
        chunks: list[Chunk],
        *,
        fingerprint: str,
        k1: float,
        b: float,
    ) -> BM25Index:
        """Fit BM25 over the chunk texts."""
        if not chunks:
            msg = "cannot build a BM25 index over zero chunks"
            raise ValueError(msg)

        with log_duration(log, "index.bm25_build", n_chunks=len(chunks)) as span:
            corpus = [tokenize(chunk.text) for chunk in chunks]
            span["n_tokens"] = sum(len(doc) for doc in corpus)
            span["vocabulary"] = len({term for doc in corpus for term in doc})
            model = BM25Okapi(corpus, k1=k1, b=b)

        return cls(
            model=model,
            chunk_ids=[chunk.chunk_id for chunk in chunks],
            fingerprint=fingerprint,
            doc_terms=[frozenset(doc) for doc in corpus],
        )

    def scores(self, query: str) -> list[float]:
        """Score every chunk against ``query``, in ``chunk_ids`` order.

        A query with no indexable tokens scores everything zero rather than
        raising: an empty result is the honest answer to an empty query.
        """
        tokens = tokenize(query)
        if not tokens:
            return [0.0] * len(self.chunk_ids)
        return [float(score) for score in self.model.get_scores(tokens)]

    def matches(self, query: str) -> list[bool]:
        """Which chunks share at least one term with ``query``, by row.

        This -- not the score -- is what decides whether a chunk is a candidate
        at all. A query with no indexable terms matches nothing.
        """
        tokens = set(tokenize(query))
        if not tokens:
            return [False] * len(self.chunk_ids)
        return [bool(tokens & terms) for terms in self.doc_terms]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "payload_version": PAYLOAD_VERSION,
            "fingerprint": self.fingerprint,
            "chunk_ids": self.chunk_ids,
            "model": self.model,
            "doc_terms": self.doc_terms,
        }
        tmp = path.with_suffix(path.suffix + ".tmp")
        try:
            tmp.write_bytes(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
        log.info("index.bm25_saved", path=str(path), n_chunks=len(self.chunk_ids))

    @classmethod
    def load(cls, path: Path, *, expected_fingerprint: str | None = None) -> BM25Index:
        """Load a saved index, refusing one built from a different corpus."""
        if not path.is_file():
            msg = f"no BM25 index at {path}; run `scriptrag index` first"
            raise IndexNotBuiltError(msg)

        payload = pickle.loads(path.read_bytes())
        if payload.get("payload_version") != PAYLOAD_VERSION:
            msg = (
                f"BM25 index at {path} has payload version "
                f"{payload.get('payload_version')}, expected {PAYLOAD_VERSION}; rebuild it"
            )
            raise IndexStaleError(msg)

        index = cls(
            model=payload["model"],
            chunk_ids=list(payload["chunk_ids"]),
            fingerprint=str(payload["fingerprint"]),
            doc_terms=list(payload["doc_terms"]),
        )
        if expected_fingerprint is not None and index.fingerprint != expected_fingerprint:
            msg = (
                f"BM25 index was built from corpus {index.fingerprint} but the chunk "
                f"record is {expected_fingerprint}; run `scriptrag index --force`"
            )
            raise IndexStaleError(msg)
        return index
