"""The parsing core of the golden-set builder.

Kept separate from the CLI so it can be tested without a terminal. The command
shows candidates and reads a line; everything that could go wrong with that
line is decided here.

Selections are 1-based because the candidates are displayed 1-based, and an
off-by-one in relevance labelling is the kind of error that never announces
itself -- it just quietly makes every configuration look slightly worse.
"""

from __future__ import annotations

import re
from typing import Any

from scriptrag.eval.golden import GoldenQuery, QueryType
from scriptrag.retrieve import Result

_RANGE = re.compile(r"^(\d+)\s*-\s*(\d+)$")
#: Words a user might reasonably type to mean "none of these".
_NONE_WORDS = frozenset({"", "none", "no", "n", "skip", "-"})


class SelectionError(ValueError):
    """Raised for a selection that cannot be interpreted, or is out of range."""


def parse_selection(text: str, n_candidates: int) -> tuple[int, ...]:
    """Turn ``"1,3-5"`` into ``(1, 3, 4, 5)``.

    Accepts commas and/or whitespace as separators and inclusive ``a-b``
    ranges. Returns an empty tuple for "none". Duplicates are collapsed and the
    result is sorted, so ``"3,1,3"`` and ``"1,3"`` mean the same thing.

    Anything out of range is an error rather than a silent clamp: a typed
    ``11`` when ten candidates were shown means the person meant something
    else, and guessing which would corrupt the labels.
    """
    cleaned = text.strip().lower()
    if cleaned in _NONE_WORDS:
        return ()

    selected: set[int] = set()
    for token in (t for t in re.split(r"[,\s]+", cleaned) if t):
        if match := _RANGE.match(token):
            low, high = int(match.group(1)), int(match.group(2))
            if low > high:
                msg = f"range {token!r} runs backwards"
                raise SelectionError(msg)
            selected.update(range(low, high + 1))
        elif token.isdigit():
            selected.add(int(token))
        else:
            msg = f"could not read {token!r}; use numbers, ranges like 2-4, or 'none'"
            raise SelectionError(msg)

    if out_of_range := sorted(n for n in selected if not 1 <= n <= n_candidates):
        listed = ", ".join(str(n) for n in out_of_range)
        msg = f"selection out of range: {listed} (1-{n_candidates} were shown)"
        raise SelectionError(msg)

    return tuple(sorted(selected))


def build_query(
    *,
    query: str,
    query_type: QueryType,
    results: list[Result],
    selection: tuple[int, ...],
    filters: dict[str, Any] | None = None,
    note: str = "",
) -> GoldenQuery:
    """Assemble a golden query from a selection over displayed candidates."""
    if not selection:
        msg = (
            "no candidates were marked relevant. A query with no answer cannot be "
            "scored, so it is not added; search again with different wording."
        )
        raise SelectionError(msg)

    chunk_ids = tuple(results[index - 1].chunk_id for index in selection)
    return GoldenQuery(
        query=query,
        query_type=query_type,
        relevant_chunk_ids=chunk_ids,
        filters=dict(filters or {}),
        note=note,
    )
