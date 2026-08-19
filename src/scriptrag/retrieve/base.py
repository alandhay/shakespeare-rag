"""The retrieval interface every configuration implements, and metadata filters.

Four retrievers will sit behind :class:`Retriever` -- BM25, dense, hybrid RRF
and reranked. They are only comparable if they are interchangeable, so the
protocol is deliberately narrow: a query, a ``k``, and an optional filter.
Anything a particular strategy needs beyond that belongs in its constructor,
not in the call.

Hand-rolled throughout. No LangChain, no LlamaIndex: every line of the
retrieval path is meant to be explicable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from scriptrag.models import Chunk

#: Filter keys the system understands. Anything else is a typo, and a typo that
#: silently matched everything would quietly invalidate an evaluation run.
FILTER_KEYS = frozenset(
    {"play", "act", "scene", "speaker", "characters_present", "work_kind", "kind"}
)


class FilterError(ValueError):
    """Raised for an unknown filter key or an unusable filter value."""


@dataclass(frozen=True, slots=True)
class Result:
    """One retrieved chunk, with its score and position."""

    chunk: Chunk
    score: float
    rank: int
    #: Which configuration produced this, e.g. ``"bm25"``.
    retriever: str
    #: For fused results, the rank this chunk held in each contributing arm,
    #: e.g. ``(("bm25", 3), ("dense", 1))``. Empty for a single-arm retriever.
    #: Recorded because "only one arm found this" is the single most useful
    #: thing to know when a hybrid result looks wrong.
    component_ranks: tuple[tuple[str, int], ...] = ()

    @property
    def chunk_id(self) -> str:
        return self.chunk.chunk_id


@runtime_checkable
class Retriever(Protocol):
    """Anything that can turn a query into a ranked list of chunks."""

    @property
    def name(self) -> str:
        """Short identifier used in logs and in the results table."""
        ...

    def search(
        self, query: str, k: int = 10, filters: dict[str, Any] | None = None
    ) -> list[Result]:
        ...


def _norm(value: str) -> str:
    return value.strip().casefold()


def _matches_name(needle: str, name: str) -> bool:
    """True when ``needle`` names the character ``name``.

    Whole-name or whole-word, never a bare substring: ``"AN"`` must not match
    ``ANTONY``, but ``"Henry"`` should match ``KING HENRY``.
    """
    target = _norm(name)
    return _norm(needle) == target or _norm(needle) in target.split()


def _strip_prefix(value: str, prefix: str) -> str:
    """``"ACT IV"`` and ``"IV"`` should both filter act four."""
    normalised = _norm(value)
    return normalised.removeprefix(_norm(prefix)).strip()


@dataclass(frozen=True, slots=True)
class ChunkFilter:
    """A validated metadata filter.

    Field semantics differ, and deliberately so -- they follow what a person
    actually types:

    * ``play`` -- case-insensitive **substring**, so ``"Hamlet"`` matches
      ``THE TRAGEDY OF HAMLET, PRINCE OF DENMARK``.
    * ``act`` / ``scene`` -- exact after dropping the ``ACT``/``SCENE`` prefix,
      so both ``"ACT IV"`` and ``"IV"`` work.
    * ``speaker`` -- whole-name or whole-word match.
    * ``characters_present`` -- **all** named characters must be present, which
      is what makes "scenes with both Hamlet and Ophelia" expressible.
    * ``work_kind`` / ``kind`` -- exact.
    """

    play: str | None = None
    act: str | None = None
    scene: str | None = None
    speaker: str | None = None
    characters_present: tuple[str, ...] = ()
    work_kind: str | None = None
    kind: str | None = None

    @classmethod
    def from_dict(cls, filters: dict[str, Any] | None) -> ChunkFilter:
        """Build from the plain dict the protocol takes. Rejects unknown keys."""
        if not filters:
            return cls()

        unknown = set(filters) - FILTER_KEYS
        if unknown:
            msg = (
                f"unknown filter key(s): {', '.join(sorted(unknown))}. "
                f"Known keys: {', '.join(sorted(FILTER_KEYS))}"
            )
            raise FilterError(msg)

        characters = filters.get("characters_present") or ()
        if isinstance(characters, str):
            characters = (characters,)
        characters = tuple(str(name) for name in characters if str(name).strip())

        def scalar(key: str) -> str | None:
            value = filters.get(key)
            if value is None:
                return None
            text = str(value).strip()
            if not text:
                msg = f"filter {key!r} was given an empty value"
                raise FilterError(msg)
            return text

        return cls(
            play=scalar("play"),
            act=scalar("act"),
            scene=scalar("scene"),
            speaker=scalar("speaker"),
            characters_present=characters,
            work_kind=scalar("work_kind"),
            kind=scalar("kind"),
        )

    @property
    def is_empty(self) -> bool:
        return not any(
            (
                self.play,
                self.act,
                self.scene,
                self.speaker,
                self.characters_present,
                self.work_kind,
                self.kind,
            )
        )

    def matches(self, chunk: Chunk) -> bool:
        """True when ``chunk`` satisfies every clause of the filter."""
        if self.play and _norm(self.play) not in _norm(chunk.play):
            return False
        if self.work_kind and _norm(self.work_kind) != _norm(chunk.work_kind):
            return False
        if self.kind and _norm(self.kind) != _norm(chunk.kind):
            return False
        if self.act and (
            chunk.act is None
            or _strip_prefix(self.act, "ACT") != _strip_prefix(chunk.act, "ACT")
        ):
            return False
        if self.scene and (
            chunk.scene is None
            or _strip_prefix(self.scene, "SCENE") != _strip_prefix(chunk.scene, "SCENE")
        ):
            return False
        if self.speaker and (
            chunk.speaker is None or not _matches_name(self.speaker, chunk.speaker)
        ):
            return False
        return all(
            any(_matches_name(needle, name) for name in chunk.characters_present)
            for needle in self.characters_present
        )

    def describe(self) -> str:
        """One-line rendering for logs and the results header."""
        parts = []
        for key in ("play", "act", "scene", "speaker", "work_kind", "kind"):
            if value := getattr(self, key):
                parts.append(f"{key}={value}")
        if self.characters_present:
            parts.append(f"characters_present={'+'.join(self.characters_present)}")
        return ", ".join(parts) or "none"
