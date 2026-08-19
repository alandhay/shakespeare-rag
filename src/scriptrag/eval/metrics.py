"""Retrieval metrics. Pure functions, no I/O, no config -- so they can be tested.

Every metric here takes a ranked list of chunk ids and a set of relevant ones,
and returns a number. That is deliberate: the arithmetic of an evaluation is
the one part that must be beyond doubt, and it is only beyond doubt if it can
be checked against hand-worked examples.

**On Recall@1.** Some golden queries have several correct answers, so recall --
*fraction of the relevant set retrieved* -- is capped at ``1/|relevant|`` at
depth 1. A query with three right answers can score at most 0.33 on Recall@1
however perfect the retriever is. That is the correct definition and it is kept,
but it makes Recall@1 hard to read on its own, so **Success@k** is reported
alongside: 1.0 if *any* relevant chunk appears in the top k. The two answer
different questions -- "how much of the answer did we find" and "did we find
anything useful" -- and both matter. Reporting only one would flatter or damn
the system depending on which.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def recall_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """Fraction of the relevant set found in the top ``k``.

    Returns 0.0 when nothing is relevant: a query with no known answer cannot
    be scored, and callers are expected to exclude such queries rather than
    average a meaningless zero.
    """
    relevant_set = set(relevant)
    if not relevant_set or k <= 0:
        return 0.0
    found = sum(1 for chunk_id in retrieved[:k] if chunk_id in relevant_set)
    return found / len(relevant_set)


def success_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """1.0 if any relevant chunk is in the top ``k``, else 0.0.

    Also called hit rate. Readable where Recall@1 is not, because it is not
    capped by the size of the relevant set.
    """
    relevant_set = set(relevant)
    if not relevant_set or k <= 0:
        return 0.0
    return 1.0 if any(chunk_id in relevant_set for chunk_id in retrieved[:k]) else 0.0


def reciprocal_rank(retrieved: Sequence[str], relevant: Sequence[str]) -> float:
    """1/rank of the first relevant result, or 0.0 if there is none.

    Not truncated at any ``k``: the caller decides how deep to retrieve, and
    truncating here would silently turn "found it at rank 12" into "never found
    it" without saying so.
    """
    relevant_set = set(relevant)
    if not relevant_set:
        return 0.0
    for rank, chunk_id in enumerate(retrieved, start=1):
        if chunk_id in relevant_set:
            return 1.0 / rank
    return 0.0


def dcg_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """Discounted cumulative gain with binary relevance.

    Uses the standard ``rel_i / log2(i + 1)`` discount, so a hit at rank 1
    contributes 1.0, at rank 2 about 0.63, at rank 3 about 0.5.
    """
    relevant_set = set(relevant)
    return sum(
        1.0 / math.log2(rank + 1)
        for rank, chunk_id in enumerate(retrieved[:k], start=1)
        if chunk_id in relevant_set
    )


def ndcg_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """DCG normalised by the best achievable ordering.

    The ideal DCG puts every relevant chunk at the top, but only as many as
    fit in ``k``. Normalising against *all* relevant chunks instead would make
    nDCG@10 unreachable for a query with twenty right answers, punishing the
    retriever for the depth the caller chose.
    """
    relevant_set = set(relevant)
    if not relevant_set or k <= 0:
        return 0.0
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(relevant_set), k) + 1))
    if ideal == 0.0:
        return 0.0
    return dcg_at_k(retrieved, relevant, k) / ideal


def percentile(values: Sequence[float], p: float) -> float:
    """Nearest-rank percentile of ``values``, where ``p`` is 0-100.

    Nearest-rank rather than interpolated: an interpolated p95 over a dozen
    queries reports a latency no query actually had, and for a diagnostic
    number an observed value is more useful than a smoothed one.
    """
    if not values:
        return 0.0
    if not 0.0 <= p <= 100.0:
        msg = f"percentile must be between 0 and 100, got {p}"
        raise ValueError(msg)
    ordered = sorted(values)
    if p == 0.0:
        return ordered[0]
    index = math.ceil(p / 100.0 * len(ordered)) - 1
    return ordered[max(0, min(index, len(ordered) - 1))]


def mean(values: Sequence[float]) -> float:
    """Arithmetic mean, or 0.0 for an empty sequence."""
    return sum(values) / len(values) if values else 0.0
