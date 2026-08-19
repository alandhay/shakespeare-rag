"""Reciprocal rank fusion.

The arithmetic is four lines; the reason for choosing it is the interesting
part, so it is written down here rather than assumed.

**RRF fuses ranks, not scores.** BM25 returns unbounded scores in roughly the
0-40 range on this corpus; the dense arm returns cosine similarities in
``[0, 1]``. Combining those directly means normalising, and every normalisation
is a decision with no obviously right answer: min-max is dominated by whichever
arm happens to produce an outlier, z-scores assume a distribution neither arm
has, and both change the answer depending on how many candidates you happened
to fetch. Ranks sidestep all of it. A chunk ranked third by BM25 contributes
exactly what a chunk ranked third by the dense arm contributes, whatever the
underlying numbers were.

**The constant ``k`` flattens the top.** A document's contribution is
``1 / (k + rank)``. With ``k = 60`` -- the value from Cormack et al.'s original
paper -- rank 1 contributes 1/61 and rank 2 contributes 1/62: nearly the same.
That is deliberate. It means a chunk both arms rank highly beats a chunk one arm
adores and the other never saw, which is the behaviour hybrid retrieval is for.
A small ``k`` would make the fusion a near-copy of whichever arm ranked first.

**A fused score is not comparable to either arm's score.** It has no meaning
beyond ordering, and specifically is not a relevance estimate. The reranker in
step 7 exists partly because of that.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from scriptrag.retrieve.base import Result


@dataclass(frozen=True, slots=True)
class FusedChunk:
    """One chunk's fused score, and where it came from."""

    chunk_id: str
    score: float
    #: Rank this chunk held in each arm that returned it, e.g.
    #: ``(("bm25", 3), ("dense", 1))``. Absent arms simply do not appear, which
    #: is what makes "only one arm found this" visible rather than inferred.
    component_ranks: tuple[tuple[str, int], ...]


def reciprocal_rank_fusion(
    ranked_lists: Mapping[str, Sequence[Result]],
    *,
    k: float = 60.0,
    weights: Mapping[str, float] | None = None,
) -> list[FusedChunk]:
    """Fuse several ranked lists into one.

    ``ranked_lists`` maps a configuration name to its results, best first.
    ``weights`` scales each arm's contribution; a missing weight is 1.0, and a
    weight of zero removes an arm without the caller having to filter it out.

    Ties are broken by chunk id so that a run is reproducible -- with the
    top of the curve deliberately flat, near-ties are common rather than
    exceptional.
    """
    if k <= 0:
        msg = f"RRF k must be positive, got {k}"
        raise ValueError(msg)

    weights = weights or {}
    scores: dict[str, float] = {}
    provenance: dict[str, list[tuple[str, int]]] = {}

    for name, results in ranked_lists.items():
        weight = float(weights.get(name, 1.0))
        for position, result in enumerate(results, start=1):
            # The retriever's own rank is trusted when present, so a caller can
            # fuse an already-sliced list without the positions shifting.
            rank = result.rank or position
            scores[result.chunk_id] = scores.get(result.chunk_id, 0.0) + weight / (k + rank)
            provenance.setdefault(result.chunk_id, []).append((name, rank))

    fused = [
        FusedChunk(
            chunk_id=chunk_id,
            score=score,
            component_ranks=tuple(sorted(provenance[chunk_id])),
        )
        for chunk_id, score in scores.items()
    ]
    fused.sort(key=lambda item: (-item.score, item.chunk_id))
    return fused
