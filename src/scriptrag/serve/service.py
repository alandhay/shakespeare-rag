"""Answering a reader's question with a whole passage and its attribution.

This is the retrieval path from the rest of the project, with two things added
that a chat interface needs and an evaluation harness does not.

**The answer is a passage, not a chunk.** Retrieval works in chunks because that
is what an index can score; a reader wants the scene. :mod:`scriptrag.passage`
does the reassembly, and this module is what decides which chunk to expand.

**Nothing is generated.** The text returned is a verbatim slice of the corpus,
carrying the work, act and scene it came from. No model writes prose here. For a
corpus where the exact words are the point, a fluent paraphrase would be the
worst possible failure -- confident, plausible, and wrong in a way the reader
cannot detect.

The configuration used is the one the evaluation harness measured best overall,
for both query classes. The reader's question is still *classified*, and the
classification is shown, but it does not pick the retriever -- see
:mod:`scriptrag.serve.reading`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from scriptrag.config import Config
from scriptrag.index.store import ChunkStore, IndexNotBuiltError
from scriptrag.ingest import IngestService
from scriptrag.logging import get_logger, log_duration
from scriptrag.passage import Passage, PassageAssembler
from scriptrag.retrieve.base import Result, Retriever
from scriptrag.retrieve.registry import available_retrievers
from scriptrag.serve.reading import Reading, read_query

log = get_logger(__name__)

#: Preference order when the caller does not name a configuration. Reranked
#: first because it measured best on both query classes; the rest are fallbacks
#: for an environment where the dense index or Bedrock is unavailable.
_PREFERENCE = ("reranked", "hybrid", "dense", "bm25")


class NotAnsweredError(RuntimeError):
    """Raised when nothing could be retrieved for a question."""


@dataclass(frozen=True, slots=True)
class Candidate:
    """One retrieved chunk expanded to the passage a reader would recognise."""

    chunk_id: str
    score: float
    rank: int
    passage: Passage
    #: Which arms found this, e.g. ``(("bm25", 3), ("dense", 1))``. Empty for a
    #: single-arm retriever; this is what lets the interface show *how* an
    #: answer was found rather than only that it was.
    found_by: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True, slots=True)
class Answer:
    """A complete response to one question."""

    query: str
    reading: Reading
    configuration: str
    best: Candidate
    alternatives: tuple[Candidate, ...]
    previous: Passage | None
    next: Passage | None
    elapsed_ms: float


class AskService:
    """Holds the index, the corpus text and the retrievers for the lifetime of a process.

    Construction is expensive -- it reads every chunk and re-ingests the corpus
    from cache to get the document text the passage assembler slices. Doing that
    once at start-up rather than per request is the difference between a 4-second
    answer and a 700-millisecond one.
    """

    def __init__(self, config: Config) -> None:
        self._config = config

        store = ChunkStore(
            config.index.dir,
            chunks_filename=config.index.chunks_filename,
            meta_filename=config.index.meta_filename,
        )
        if not store.exists():
            msg = (
                "no chunk index found. Run `scriptrag index` before serving, "
                "and `scriptrag index --dense` for semantic search."
            )
            raise IndexNotBuiltError(msg)

        self._chunks = store.read_chunks()
        self._meta = store.read_meta()
        documents = IngestService.from_config(config).run().documents
        self._assembler = PassageAssembler(self._chunks, documents)

        self._retrievers, self._unavailable = available_retrievers(config)
        if not self._retrievers:
            reasons = "; ".join(f"{k}: {v}" for k, v in self._unavailable.items())
            msg = f"no retrieval configuration could be built. {reasons}"
            raise IndexNotBuiltError(msg)

        self._works = sorted({chunk.play for chunk in self._chunks})
        log.info(
            "serve.ready",
            chunks=len(self._chunks),
            works=len(self._works),
            configurations=sorted(self._retrievers),
            unavailable=sorted(self._unavailable),
            fingerprint=self._meta.fingerprint,
        )

    # ----------------------------------------------------------- properties --

    @property
    def works(self) -> list[str]:
        return list(self._works)

    @property
    def configurations(self) -> list[str]:
        return sorted(self._retrievers)

    @property
    def unavailable(self) -> dict[str, str]:
        return dict(self._unavailable)

    @property
    def fingerprint(self) -> str:
        return self._meta.fingerprint

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def default_configuration(self) -> str:
        """The best configuration actually available in this environment."""
        for name in _PREFERENCE:
            if name in self._retrievers:
                return name
        return self.configurations[0]

    # --------------------------------------------------------------- asking --

    def ask(
        self,
        query: str,
        *,
        configuration: str | None = None,
        alternatives: int = 4,
        filters: dict[str, Any] | None = None,
    ) -> Answer:
        """Retrieve, expand to whole passages, and attribute."""
        text = query.strip()
        if not text:
            msg = "ask me about a scene, a line, or a character"
            raise NotAnsweredError(msg)

        name = (configuration or self.default_configuration()).strip().lower()
        retriever = self._retrievers.get(name)
        if retriever is None:
            known = ", ".join(self.configurations)
            msg = f"configuration {name!r} is not available here. Available: {known}"
            raise NotAnsweredError(msg)

        reading = read_query(text)
        started = time.perf_counter()
        with log_duration(log, "serve.ask", query=text, configuration=name) as timing:
            results = self._search(retriever, text, alternatives + 1, filters)
            timing["hits"] = len(results)
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        if not results:
            msg = "nothing in the corpus matched that. Try naming a character or quoting a line."
            raise NotAnsweredError(msg)

        candidates = self._expand(results, text)
        best = candidates[0]
        previous, following = self._assembler.neighbours(best.passage)

        return Answer(
            query=text,
            reading=reading,
            configuration=name,
            best=best,
            alternatives=tuple(candidates[1:]),
            previous=previous,
            next=following,
            elapsed_ms=round(elapsed_ms, 1),
        )

    @staticmethod
    def _search(
        retriever: Retriever, query: str, k: int, filters: dict[str, Any] | None
    ) -> list[Result]:
        return retriever.search(query, k=k, filters=filters)

    def _expand(self, results: list[Result], query: str) -> list[Candidate]:
        """Turn ranked chunks into passages, collapsing duplicates.

        Two chunks of the same scene are one answer, not two. Whichever ranked
        higher wins, because that is the evidence the retriever actually had.
        """
        seen: set[str] = set()
        candidates: list[Candidate] = []
        for result in results:
            passage = self._assembler.passage_for(result.chunk_id, query=query)
            if passage is None or passage.passage_id in seen:
                continue
            seen.add(passage.passage_id)
            candidates.append(
                Candidate(
                    chunk_id=result.chunk_id,
                    score=result.score,
                    rank=result.rank,
                    passage=passage,
                    found_by=result.component_ranks,
                )
            )
        return candidates

    def passage(self, chunk_id: str, *, query: str = "") -> Passage:
        """Expand one chunk on demand, for a reader opening an alternative."""
        passage = self._assembler.passage_for(chunk_id, query=query)
        if passage is None:
            msg = f"no passage for chunk {chunk_id!r}"
            raise NotAnsweredError(msg)
        return passage
