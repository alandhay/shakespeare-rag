"""Tests for reciprocal rank fusion and the hybrid retriever.

The fusion arithmetic is checked against values computed by hand. It is four
lines of code that decide the ordering of every hybrid result, so "it matches
what the function returns" would not be a test of anything.
"""

from __future__ import annotations

from itertools import pairwise
from typing import Any

import pytest

from conftest import make_chunk
from scriptrag.models import Chunk
from scriptrag.retrieve.base import Result
from scriptrag.retrieve.fusion import reciprocal_rank_fusion
from scriptrag.retrieve.hybrid import HybridRetriever

K = 60.0


def results(name: str, chunk_ids: list[str]) -> list[Result]:
    return [
        Result(
            chunk=make_chunk(chunk_id, f"text of {chunk_id}"),
            score=1.0 / rank,
            rank=rank,
            retriever=name,
        )
        for rank, chunk_id in enumerate(chunk_ids, start=1)
    ]


class ScriptedArm:
    """Returns a fixed ranking, so fusion can be predicted exactly."""

    def __init__(self, name: str, ranking: list[str], chunks: dict[str, Chunk]) -> None:
        self._name = name
        self._ranking = ranking
        self._chunks = chunks
        self.last_k: int | None = None
        self.last_filters: dict[str, Any] | None = None

    @property
    def name(self) -> str:
        return self._name

    def search(
        self, query: str, k: int = 10, filters: dict[str, Any] | None = None
    ) -> list[Result]:
        self.last_k = k
        self.last_filters = filters
        return [
            Result(
                chunk=self._chunks[chunk_id],
                score=1.0 / rank,
                rank=rank,
                retriever=self._name,
            )
            for rank, chunk_id in enumerate(self._ranking[:k], start=1)
        ]


class TestReciprocalRankFusion:
    def test_a_single_list_keeps_its_order(self) -> None:
        fused = reciprocal_rank_fusion({"bm25": results("bm25", ["a", "b", "c"])}, k=K)
        assert [f.chunk_id for f in fused] == ["a", "b", "c"]

    def test_score_matches_the_formula(self) -> None:
        fused = reciprocal_rank_fusion({"bm25": results("bm25", ["a", "b"])}, k=K)
        assert fused[0].score == pytest.approx(1 / 61)
        assert fused[1].score == pytest.approx(1 / 62)

    def test_agreement_between_arms_accumulates(self) -> None:
        """A chunk both arms rank first beats one only a single arm loves."""
        fused = reciprocal_rank_fusion(
            {"bm25": results("bm25", ["both", "x"]), "dense": results("dense", ["both", "y"])},
            k=K,
        )
        by_id = {f.chunk_id: f.score for f in fused}
        assert by_id["both"] == pytest.approx(2 / 61)
        assert fused[0].chunk_id == "both"

    def test_two_mid_rankings_beat_one_first_place(self) -> None:
        """The behaviour hybrid retrieval exists for.

        One arm's rank 1 scores 1/61 = 0.0164. Both arms' rank 10 scores
        2/70 = 0.0286, so the chunk both arms merely liked wins.
        """
        fused = reciprocal_rank_fusion(
            {
                "bm25": results("bm25", [f"filler{i}" for i in range(9)] + ["shared"]),
                "dense": results("dense", ["solo"] + [f"other{i}" for i in range(8)] + ["shared"]),
            },
            k=K,
        )
        by_id = {f.chunk_id: f.score for f in fused}
        assert by_id["shared"] > by_id["solo"]

    def test_the_top_of_the_curve_is_deliberately_flat(self) -> None:
        """Rank 1 and rank 2 differ by under 2% with k=60."""
        fused = reciprocal_rank_fusion({"bm25": results("bm25", ["a", "b"])}, k=K)
        assert fused[0].score / fused[1].score < 1.02

    def test_k_controls_how_much_agreement_is_worth(self) -> None:
        """Which is why k=60 rather than something small.

        `solo` is rank 1 in one arm; `shared` is rank 10 in both. With k=0.5 a
        single first place dominates (0.667 vs 0.190) and fusion is close to a
        copy of whichever arm ranked first. With k=60 the top flattens and
        agreement wins (0.0164 vs 0.0286), which is the point of fusing.
        """
        lists = {
            "bm25": results("bm25", ["solo", *[f"f{i}" for i in range(8)], "shared"]),
            "dense": results("dense", [*[f"g{i}" for i in range(9)], "shared"]),
        }
        def scores(k: float) -> dict[str, float]:
            return {f.chunk_id: f.score for f in reciprocal_rank_fusion(lists, k=k)}

        sharp, flat = scores(0.5), scores(K)
        assert sharp["solo"] > sharp["shared"]
        assert flat["shared"] > flat["solo"]

    def test_ranks_are_fused_not_scores(self) -> None:
        """The whole reason for RRF: incomparable score scales must not matter."""
        big = [
            Result(chunk=make_chunk(cid, "x"), score=1000.0 * (3 - i), rank=i + 1, retriever="a")
            for i, cid in enumerate(["p", "q"])
        ]
        small = [
            Result(chunk=make_chunk(cid, "x"), score=0.001 * (3 - i), rank=i + 1, retriever="b")
            for i, cid in enumerate(["p", "q"])
        ]
        assert [f.chunk_id for f in reciprocal_rank_fusion({"a": big}, k=K)] == [
            f.chunk_id for f in reciprocal_rank_fusion({"b": small}, k=K)
        ]

    def test_weights_scale_contributions(self) -> None:
        lists = {"bm25": results("bm25", ["a"]), "dense": results("dense", ["b"])}
        fused = reciprocal_rank_fusion(lists, k=K, weights={"bm25": 2.0, "dense": 1.0})
        by_id = {f.chunk_id: f.score for f in fused}
        assert by_id["a"] == pytest.approx(2 / 61)
        assert by_id["b"] == pytest.approx(1 / 61)
        assert fused[0].chunk_id == "a"

    def test_a_zero_weight_removes_an_arm(self) -> None:
        fused = reciprocal_rank_fusion(
            {"bm25": results("bm25", ["a"]), "dense": results("dense", ["b"])},
            k=K,
            weights={"dense": 0.0},
        )
        assert {f.chunk_id: f.score for f in fused}["b"] == 0.0
        assert fused[0].chunk_id == "a"

    def test_a_missing_weight_defaults_to_one(self) -> None:
        fused = reciprocal_rank_fusion(
            {"bm25": results("bm25", ["a"])}, k=K, weights={"dense": 5.0}
        )
        assert fused[0].score == pytest.approx(1 / 61)

    def test_provenance_records_every_contributing_arm(self) -> None:
        fused = reciprocal_rank_fusion(
            {"bm25": results("bm25", ["x", "both"]), "dense": results("dense", ["both"])}, k=K
        )
        by_id = {f.chunk_id: f.component_ranks for f in fused}
        assert by_id["both"] == (("bm25", 2), ("dense", 1))
        assert by_id["x"] == (("bm25", 1),)

    def test_scores_are_non_increasing(self) -> None:
        fused = reciprocal_rank_fusion(
            {"bm25": results("bm25", list("abcdef")), "dense": results("dense", list("fedcba"))},
            k=K,
        )
        assert all(a.score >= b.score for a, b in pairwise(fused))

    def test_ties_break_on_chunk_id_for_reproducibility(self) -> None:
        """Near-ties are common precisely because the top of the curve is flat."""
        lists = {"bm25": results("bm25", ["b", "a"]), "dense": results("dense", ["a", "b"])}
        first = [f.chunk_id for f in reciprocal_rank_fusion(lists, k=K)]
        second = [f.chunk_id for f in reciprocal_rank_fusion(lists, k=K)]
        assert first == second == ["a", "b"]

    def test_empty_input(self) -> None:
        assert reciprocal_rank_fusion({}, k=K) == []
        assert reciprocal_rank_fusion({"bm25": []}, k=K) == []

    def test_a_non_positive_k_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="must be positive"):
            reciprocal_rank_fusion({"bm25": results("bm25", ["a"])}, k=0.0)


class TestHybridRetriever:
    def _chunks(self) -> dict[str, Chunk]:
        return {
            cid: make_chunk(cid, f"text of {cid}", play="HAMLET" if cid == "h" else "OTHER")
            for cid in ("a", "b", "c", "h", "solo")
        }

    def _hybrid(self, **kwargs: Any) -> tuple[HybridRetriever, dict[str, ScriptedArm]]:
        chunks = self._chunks()
        arms = {
            "bm25": ScriptedArm("bm25", ["a", "b", "c"], chunks),
            "dense": ScriptedArm("dense", ["solo", "a", "h"], chunks),
        }
        hybrid = HybridRetriever(
            dict(arms), list(chunks.values()), rrf_k=K, **kwargs
        )
        return hybrid, arms

    def test_fuses_both_arms(self) -> None:
        hybrid, _ = self._hybrid()
        found = {r.chunk_id for r in hybrid.search("q", k=10)}
        assert found == {"a", "b", "c", "solo", "h"}

    def test_agreement_wins(self) -> None:
        """`a` is the only chunk both arms return."""
        hybrid, _ = self._hybrid()
        assert hybrid.search("q", k=1)[0].chunk_id == "a"

    def test_results_are_labelled_hybrid(self) -> None:
        hybrid, _ = self._hybrid()
        assert all(r.retriever == "hybrid" for r in hybrid.search("q", k=5))

    def test_results_carry_component_ranks(self) -> None:
        hybrid, _ = self._hybrid()
        by_id = {r.chunk_id: r.component_ranks for r in hybrid.search("q", k=10)}
        assert by_id["a"] == (("bm25", 1), ("dense", 2))
        assert by_id["solo"] == (("dense", 1),)

    def test_ranks_are_sequential(self) -> None:
        hybrid, _ = self._hybrid()
        assert [r.rank for r in hybrid.search("q", k=5)] == [1, 2, 3, 4, 5]

    def test_k_is_respected(self) -> None:
        hybrid, _ = self._hybrid()
        assert len(hybrid.search("q", k=2)) == 2

    def test_arms_are_searched_deeper_than_k(self) -> None:
        """A chunk one arm ranks 30th cannot surface if each arm is asked for 10."""
        hybrid, arms = self._hybrid(candidate_k=50)
        hybrid.search("q", k=5)
        assert all(arm.last_k == 50 for arm in arms.values())

    def test_candidate_depth_never_falls_below_k(self) -> None:
        hybrid, arms = self._hybrid(candidate_k=2)
        hybrid.search("q", k=25)
        assert all(arm.last_k == 25 for arm in arms.values())

    def test_filters_reach_every_arm(self) -> None:
        """Filtering after fusion would let non-matches eat candidate slots."""
        hybrid, arms = self._hybrid()
        hybrid.search("q", k=5, filters={"play": "HAMLET"})
        assert all(arm.last_filters == {"play": "HAMLET"} for arm in arms.values())

    def test_a_bad_filter_fails_before_any_arm_runs(self) -> None:
        from scriptrag.retrieve import FilterError

        hybrid, arms = self._hybrid()
        with pytest.raises(FilterError):
            hybrid.search("q", k=5, filters={"nonsense": "x"})
        assert all(arm.last_k is None for arm in arms.values())

    def test_weights_are_honoured(self) -> None:
        chunks = self._chunks()
        arms = {
            "bm25": ScriptedArm("bm25", ["a"], chunks),
            "dense": ScriptedArm("dense", ["solo"], chunks),
        }
        hybrid = HybridRetriever(
            arms, list(chunks.values()), rrf_k=K, weights={"bm25": 0.0, "dense": 1.0}
        )
        assert hybrid.search("q", k=1)[0].chunk_id == "solo"

    def test_no_arms_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="at least one arm"):
            HybridRetriever({}, [])

    def test_an_arm_failing_fails_the_search(self) -> None:
        """A hybrid that quietly degrades would still be labelled `hybrid`."""

        class BrokenArm(ScriptedArm):
            def search(
                self, query: str, k: int = 10, filters: dict[str, Any] | None = None
            ) -> list[Result]:
                msg = "Bedrock unavailable"
                raise RuntimeError(msg)

        chunks = self._chunks()
        hybrid = HybridRetriever(
            {
                "bm25": ScriptedArm("bm25", ["a"], chunks),
                "dense": BrokenArm("dense", ["b"], chunks),
            },
            list(chunks.values()),
        )
        with pytest.raises(RuntimeError, match="Bedrock unavailable"):
            hybrid.search("q", k=5)

    def test_satisfies_the_retriever_protocol(self) -> None:
        from scriptrag.retrieve import Retriever

        hybrid, _ = self._hybrid()
        assert isinstance(hybrid, Retriever)
