"""Turning an externally-authored query list into a golden set.

The point of writing queries elsewhere is independence: a benchmark authored by
whoever built the retriever tends to ask the questions it can already answer.
But an outside author cannot know this corpus's chunk ids, so they supply a
**locator** instead -- a verbatim phrase from the passage that answers the query
-- and this module turns locators into ids.

That indirection is also the quality gate. A locator is checked against the
actual corpus, so a misremembered line, a paraphrase, or a phrase that turns out
to be common across the histories is caught here rather than becoming a golden
answer that every configuration silently fails. **A wrong label is worse than no
label**: it looks like a retrieval problem forever.

Matching is done on normalised text -- the same fold used by the BM25 analysis
chain -- so a straight apostrophe matches Gutenberg's curly one. Without that,
``strain'd`` typed by an author would never match ``strain'd`` in the text, and
perfectly good queries would be rejected for a typographic detail.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from scriptrag.eval.golden import GoldenQuery, GoldenSetError, QueryType
from scriptrag.index.tokenize import normalise
from scriptrag.logging import get_logger
from scriptrag.models import Chunk

log = get_logger(__name__)

#: Below this, a locator is too short to identify a passage reliably.
MIN_LOCATOR_CHARS = 12


@dataclass(frozen=True, slots=True)
class Candidate:
    """One query as supplied by the external author, before verification."""

    query: str
    query_type: QueryType
    locators: tuple[str, ...]
    work: str = ""
    act: str = ""
    scene: str = ""
    note: str = ""

    @classmethod
    def from_dict(cls, payload: dict[str, Any], *, where: str = "") -> Candidate:
        location = f" ({where})" if where else ""

        query = str(payload.get("query", "")).strip()
        if not query:
            msg = f"missing a non-empty 'query'{location}"
            raise GoldenSetError(msg)

        raw_type = str(payload.get("query_type", "")).strip().lower()
        if raw_type not in {t.value for t in QueryType}:
            allowed = ", ".join(sorted(t.value for t in QueryType))
            msg = f"query_type must be one of {allowed}, got {raw_type!r}{location}"
            raise GoldenSetError(msg)

        raw = payload.get("locators") or payload.get("locator") or []
        if isinstance(raw, str):
            raw = [raw]
        locators = tuple(str(item).strip() for item in raw if str(item).strip())
        if not locators:
            msg = f"query {query!r} has no locators{location}"
            raise GoldenSetError(msg)

        return cls(
            query=query,
            query_type=QueryType(raw_type),
            locators=locators,
            work=str(payload.get("work", "")).strip(),
            act=str(payload.get("act", "")).strip(),
            scene=str(payload.get("scene", "")).strip(),
            note=str(payload.get("note", "")).strip(),
        )


@dataclass(slots=True)
class Resolution:
    """What became of one candidate."""

    candidate: Candidate
    chunk_ids: list[str] = field(default_factory=list)
    #: Why a locator could not be used. Empty means everything resolved.
    problems: list[str] = field(default_factory=list)
    #: Non-fatal disagreements, e.g. the located passage is in another play.
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.chunk_ids) and not self.problems

    def to_golden(self) -> GoldenQuery:
        return GoldenQuery(
            query=self.candidate.query,
            query_type=self.candidate.query_type,
            relevant_chunk_ids=tuple(self.chunk_ids),
            note=self.candidate.note,
        )


def _index_text(chunks: Sequence[Chunk]) -> list[tuple[Chunk, str]]:
    """Chunks paired with their normalised, case-folded text, for matching."""
    return [(chunk, normalise(chunk.text).casefold()) for chunk in chunks]


def _matches(needle: str, haystacks: Sequence[tuple[Chunk, str]]) -> list[Chunk]:
    folded = normalise(needle).casefold()
    return [chunk for chunk, text in haystacks if folded in text]


def _mismatch(candidate: Candidate, chunk: Chunk) -> str | None:
    """Describe a disagreement between the stated location and the match.

    A warning rather than a rejection: the author's act/scene may be off by one
    while the locator is perfectly good, and the locator is the authority. But a
    *play* mismatch usually means the phrase was misattributed, so it is worth
    seeing.
    """
    if (
        candidate.work
        and normalise(candidate.work).casefold() not in normalise(chunk.play).casefold()
    ):
        return f"said {candidate.work!r} but the phrase is in {chunk.play!r}"
    if candidate.act and chunk.act and candidate.act.casefold() != chunk.act.casefold():
        return f"said {candidate.act} but the phrase is in {chunk.act}"
    return None


def resolve(candidates: Iterable[Candidate], chunks: Sequence[Chunk]) -> list[Resolution]:
    """Turn locators into chunk ids, reporting anything unverifiable."""
    haystacks = _index_text(chunks)
    resolutions: list[Resolution] = []

    for candidate in candidates:
        resolution = Resolution(candidate=candidate)
        for locator in candidate.locators:
            if len(locator) < MIN_LOCATOR_CHARS:
                resolution.problems.append(
                    f"locator {locator!r} is too short to identify a passage"
                )
                continue

            found = _matches(locator, haystacks)
            if not found:
                # Nearly always a misremembered line or a paraphrase.
                resolution.problems.append(f"locator {locator!r} appears nowhere in the corpus")
                continue
            if len(found) > 1:
                where = ", ".join(c.chunk_id for c in found[:3])
                resolution.problems.append(
                    f"locator {locator!r} matches {len(found)} passages ({where}...); "
                    f"it needs to be more distinctive"
                )
                continue

            chunk = found[0]
            if (note := _mismatch(candidate, chunk)) is not None:
                resolution.warnings.append(f"{locator!r}: {note}")
            if chunk.chunk_id not in resolution.chunk_ids:
                resolution.chunk_ids.append(chunk.chunk_id)

        resolutions.append(resolution)

    return resolutions


def read_candidates(path: Path) -> list[Candidate]:
    """Read the external author's JSONL. Raises on the first unusable line."""
    if not path.is_file():
        msg = f"no candidate file at {path}"
        raise GoldenSetError(msg)

    candidates: list[Candidate] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        # Tolerate markdown fences: a model asked for JSONL often adds them,
        # and failing the whole import over three backticks helps nobody.
        if not stripped or stripped.startswith("```"):
            continue
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError as exc:
            msg = f"invalid JSON at {path.name} line {number}: {exc}"
            raise GoldenSetError(msg) from exc
        candidates.append(Candidate.from_dict(payload, where=f"{path.name} line {number}"))

    if not candidates:
        msg = f"{path} contained no queries"
        raise GoldenSetError(msg)
    return candidates


def summarise(resolutions: Sequence[Resolution]) -> dict[str, int]:
    accepted = [r for r in resolutions if r.ok]
    return {
        "total": len(resolutions),
        "accepted": len(accepted),
        "rejected": len(resolutions) - len(accepted),
        "with_warnings": sum(1 for r in accepted if r.warnings),
        "lexical": sum(1 for r in accepted if r.candidate.query_type is QueryType.LEXICAL),
        "semantic": sum(1 for r in accepted if r.candidate.query_type is QueryType.SEMANTIC),
        "multi_answer": sum(1 for r in accepted if len(r.chunk_ids) > 1),
    }
