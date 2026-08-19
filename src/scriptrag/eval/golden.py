"""The golden set: hand-written queries and the chunks that answer them.

One JSON object per line, so the file can be appended to safely, diffed
line-by-line in review, and edited by hand without a parser. Every line needs
``query``, ``query_type`` and ``relevant_chunk_ids``; everything else is
optional.

The part that matters most here is :func:`validate`. A golden query whose
``relevant_chunk_ids`` no longer exist -- because the corpus changed, or the
chunking config moved, or a play was renamed -- does not raise anything. It
just scores zero, for every configuration, forever, and drags the averages
down in a way that looks like a retrieval problem rather than a bookkeeping
one. So the ids are checked against the index before any run, and a mismatch
stops the run rather than quietly biasing it.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from scriptrag.logging import get_logger

log = get_logger(__name__)

_NON_SLUG = re.compile(r"[^a-z0-9]+")
#: Keeps a query id readable while staying unique on the hash.
_MAX_SLUG_CHARS = 40


class QueryType(StrEnum):
    """Which retrieval strategy a query is meant to exercise.

    The whole point of the project is that these two behave differently, so
    every result is broken down by this field.
    """

    #: Asks about meaning: "the scene where the two brothers argue".
    SEMANTIC = "semantic"
    #: Asks about wording: "the line about the quality of mercy".
    LEXICAL = "lexical"


class GoldenSetError(ValueError):
    """Raised for a malformed golden file or an unusable query."""


def make_query_id(query: str) -> str:
    """Deterministic, readable id for a query.

    Derived from the text so that adding the same query twice is detectable,
    and so ids stay stable across edits to unrelated lines.
    """
    slug = _NON_SLUG.sub("-", query.lower()).strip("-") or "query"
    if len(slug) > _MAX_SLUG_CHARS:
        slug = slug[:_MAX_SLUG_CHARS].rstrip("-")
    digest = hashlib.sha1(query.encode("utf-8"), usedforsecurity=False).hexdigest()[:6]
    return f"{slug}-{digest}"


@dataclass(frozen=True, slots=True)
class GoldenQuery:
    """One hand-labelled query."""

    query: str
    query_type: QueryType
    relevant_chunk_ids: tuple[str, ...]
    #: Optional metadata filter applied when the query is run, so a golden
    #: query can exercise filtered retrieval as well as plain retrieval.
    filters: dict[str, Any] = field(default_factory=dict)
    #: Free text for the author: why these chunks, what makes it hard.
    note: str = ""

    @property
    def query_id(self) -> str:
        return make_query_id(self.query)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "query": self.query,
            "query_type": self.query_type.value,
            "relevant_chunk_ids": list(self.relevant_chunk_ids),
        }
        if self.filters:
            payload["filters"] = self.filters
        if self.note:
            payload["note"] = self.note
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any], *, where: str = "") -> GoldenQuery:
        location = f" ({where})" if where else ""

        query = str(payload.get("query", "")).strip()
        if not query:
            msg = f"golden query is missing a non-empty 'query'{location}"
            raise GoldenSetError(msg)

        raw_type = str(payload.get("query_type", "")).strip().lower()
        if raw_type not in {t.value for t in QueryType}:
            allowed = ", ".join(sorted(t.value for t in QueryType))
            msg = f"query_type must be one of {allowed}, got {raw_type!r}{location}"
            raise GoldenSetError(msg)

        raw_ids = payload.get("relevant_chunk_ids", [])
        if isinstance(raw_ids, str):
            raw_ids = [raw_ids]
        ids = tuple(dict.fromkeys(str(i).strip() for i in raw_ids if str(i).strip()))
        if not ids:
            # A query with no answer cannot be scored; averaging a guaranteed
            # zero into the results would understate every configuration.
            msg = f"golden query {query!r} has no relevant_chunk_ids{location}"
            raise GoldenSetError(msg)

        filters = payload.get("filters") or {}
        if not isinstance(filters, dict):
            msg = f"filters must be an object for query {query!r}{location}"
            raise GoldenSetError(msg)

        return cls(
            query=query,
            query_type=QueryType(raw_type),
            relevant_chunk_ids=ids,
            filters=dict(filters),
            note=str(payload.get("note", "")),
        )


def load_golden(path: Path) -> list[GoldenQuery]:
    """Read a golden file. Raises on the first malformed line, naming it."""
    if not path.is_file():
        msg = f"no golden set at {path}; create one with `scriptrag golden add`"
        raise GoldenSetError(msg)

    queries: list[GoldenQuery] = []
    seen: dict[str, int] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        where = f"{path.name} line {number}"
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            msg = f"invalid JSON at {where}: {exc}"
            raise GoldenSetError(msg) from exc

        query = GoldenQuery.from_dict(payload, where=where)
        if (first := seen.get(query.query_id)) is not None:
            msg = (
                f"duplicate query at {where}: {query.query!r} already appears on "
                f"line {first}. Merge their relevant_chunk_ids instead."
            )
            raise GoldenSetError(msg)
        seen[query.query_id] = number
        queries.append(query)

    return queries


def append_golden(path: Path, query: GoldenQuery) -> None:
    """Append one query. Refuses to add a query the file already has."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        existing = {q.query_id for q in load_golden(path)}
        if query.query_id in existing:
            msg = (
                f"{query.query!r} is already in {path.name}. Edit that line to add "
                f"more relevant chunks rather than appending a second copy."
            )
            raise GoldenSetError(msg)

    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(query.to_dict(), ensure_ascii=False) + "\n")
    log.info(
        "golden.appended",
        path=str(path),
        query_id=query.query_id,
        query_type=query.query_type.value,
        n_relevant=len(query.relevant_chunk_ids),
    )


@dataclass(frozen=True, slots=True)
class ValidationProblem:
    query_id: str
    query: str
    missing_chunk_ids: tuple[str, ...]


def validate(
    queries: Iterable[GoldenQuery], known_chunk_ids: Iterable[str]
) -> list[ValidationProblem]:
    """Find golden queries pointing at chunks the index does not contain.

    Returns one problem per affected query. An empty list means the golden set
    and the index agree.
    """
    known = set(known_chunk_ids)
    problems: list[ValidationProblem] = []
    for query in queries:
        missing = tuple(cid for cid in query.relevant_chunk_ids if cid not in known)
        if missing:
            problems.append(
                ValidationProblem(
                    query_id=query.query_id, query=query.query, missing_chunk_ids=missing
                )
            )
    return problems


def counts_by_type(queries: Iterable[GoldenQuery]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for query in queries:
        counts[query.query_type.value] = counts.get(query.query_type.value, 0) + 1
    return counts
