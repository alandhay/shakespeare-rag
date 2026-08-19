"""Tests for the retrieval metrics.

These are the numbers the whole project reports, so they are checked against
hand-worked values rather than against the implementation's own output. Where a
constant looks arbitrary the working is written out in the test.
"""

from __future__ import annotations

import math
from typing import ClassVar

import pytest

from scriptrag.eval.metrics import (
    dcg_at_k,
    mean,
    ndcg_at_k,
    percentile,
    recall_at_k,
    reciprocal_rank,
    success_at_k,
)

RANKED = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"]


class TestRecallAtK:
    def test_single_relevant_found_at_rank_one(self) -> None:
        assert recall_at_k(RANKED, ["a"], 1) == 1.0

    def test_single_relevant_below_the_cut(self) -> None:
        assert recall_at_k(RANKED, ["f"], 5) == 0.0
        assert recall_at_k(RANKED, ["f"], 10) == 1.0

    def test_fraction_of_the_relevant_set(self) -> None:
        # Two of the three relevant chunks are inside the top 5.
        assert recall_at_k(RANKED, ["a", "c", "j"], 5) == pytest.approx(2 / 3)

    def test_recall_at_1_is_capped_by_the_size_of_the_relevant_set(self) -> None:
        """The documented consequence of using recall rather than hit rate."""
        assert recall_at_k(RANKED, ["a", "b", "c"], 1) == pytest.approx(1 / 3)

    def test_extra_relevant_chunks_never_exceed_one(self) -> None:
        assert recall_at_k(RANKED, ["a", "b"], 10) == 1.0

    def test_no_relevant_set_scores_zero(self) -> None:
        assert recall_at_k(RANKED, [], 5) == 0.0

    def test_k_of_zero_or_less(self) -> None:
        assert recall_at_k(RANKED, ["a"], 0) == 0.0
        assert recall_at_k(RANKED, ["a"], -1) == 0.0

    def test_empty_result_list(self) -> None:
        assert recall_at_k([], ["a"], 5) == 0.0

    def test_k_beyond_the_result_list(self) -> None:
        assert recall_at_k(["a"], ["a"], 100) == 1.0


class TestSuccessAtK:
    def test_one_if_anything_relevant_is_in_the_top_k(self) -> None:
        assert success_at_k(RANKED, ["c"], 5) == 1.0

    def test_zero_if_nothing_is(self) -> None:
        assert success_at_k(RANKED, ["z"], 5) == 0.0

    def test_not_capped_by_the_size_of_the_relevant_set(self) -> None:
        """This is exactly where success differs from recall, and why it exists."""
        assert success_at_k(RANKED, ["a", "b", "c"], 1) == 1.0
        assert recall_at_k(RANKED, ["a", "b", "c"], 1) == pytest.approx(1 / 3)

    def test_boundary_at_exactly_k(self) -> None:
        assert success_at_k(RANKED, ["e"], 5) == 1.0
        assert success_at_k(RANKED, ["f"], 5) == 0.0

    def test_empty_inputs(self) -> None:
        assert success_at_k([], ["a"], 5) == 0.0
        assert success_at_k(RANKED, [], 5) == 0.0


class TestReciprocalRank:
    def test_first_position(self) -> None:
        assert reciprocal_rank(RANKED, ["a"]) == 1.0

    def test_third_position(self) -> None:
        assert reciprocal_rank(RANKED, ["c"]) == pytest.approx(1 / 3)

    def test_uses_the_first_relevant_not_the_best(self) -> None:
        assert reciprocal_rank(RANKED, ["j", "b"]) == pytest.approx(1 / 2)

    def test_missing_scores_zero(self) -> None:
        assert reciprocal_rank(RANKED, ["z"]) == 0.0

    def test_is_not_truncated_at_ten(self) -> None:
        """Truncating here would turn "found at 12" into "never found"."""
        long_list = [f"x{i}" for i in range(20)]
        assert reciprocal_rank(long_list, ["x11"]) == pytest.approx(1 / 12)

    def test_no_relevant_set(self) -> None:
        assert reciprocal_rank(RANKED, []) == 0.0


class TestDcg:
    def test_hit_at_rank_one_contributes_one(self) -> None:
        assert dcg_at_k(RANKED, ["a"], 10) == pytest.approx(1.0)

    def test_discount_matches_the_formula(self) -> None:
        # rank 2 -> 1/log2(3) = 0.6309...
        assert dcg_at_k(RANKED, ["b"], 10) == pytest.approx(1 / math.log2(3))

    def test_hits_accumulate(self) -> None:
        expected = 1 / math.log2(2) + 1 / math.log2(3)
        assert dcg_at_k(RANKED, ["a", "b"], 10) == pytest.approx(expected)

    def test_respects_the_cut(self) -> None:
        assert dcg_at_k(RANKED, ["f"], 5) == 0.0


class TestNdcg:
    def test_perfect_ordering_is_one(self) -> None:
        assert ndcg_at_k(RANKED, ["a", "b", "c"], 10) == pytest.approx(1.0)

    def test_single_relevant_at_rank_two(self) -> None:
        # DCG = 1/log2(3); ideal = 1/log2(2) = 1.
        assert ndcg_at_k(RANKED, ["b"], 10) == pytest.approx(1 / math.log2(3))

    def test_nothing_retrieved_is_zero(self) -> None:
        assert ndcg_at_k(RANKED, ["z"], 10) == 0.0

    def test_is_between_zero_and_one(self) -> None:
        for relevant in (["a"], ["e"], ["a", "j"], ["b", "c", "d"]):
            value = ndcg_at_k(RANKED, relevant, 10)
            assert 0.0 <= value <= 1.0

    def test_ideal_is_capped_at_k_not_at_the_relevant_set_size(self) -> None:
        """Twenty right answers must not make nDCG@10 unreachable."""
        relevant = [*RANKED[:10], "k", "l", "m"]
        assert ndcg_at_k(RANKED, relevant, 10) == pytest.approx(1.0)

    def test_ordering_matters(self) -> None:
        early = ndcg_at_k(RANKED, ["a"], 10)
        late = ndcg_at_k(RANKED, ["j"], 10)
        assert early > late

    def test_empty_inputs(self) -> None:
        assert ndcg_at_k(RANKED, [], 10) == 0.0
        assert ndcg_at_k(RANKED, ["a"], 0) == 0.0


class TestPercentile:
    def test_median_of_an_odd_sample(self) -> None:
        assert percentile([1.0, 2.0, 3.0], 50) == 2.0

    def test_nearest_rank_returns_an_observed_value(self) -> None:
        """An interpolated p95 reports a latency no query actually had."""
        values = [1.0, 2.0, 3.0, 4.0]
        assert percentile(values, 50) in values
        assert percentile(values, 95) in values

    def test_p95_of_twenty(self) -> None:
        # ceil(0.95 * 20) = 19 -> zero-based index 18 -> the 19th value.
        assert percentile([float(i) for i in range(1, 21)], 95) == 19.0

    def test_p100_is_the_maximum(self) -> None:
        assert percentile([5.0, 1.0, 9.0], 100) == 9.0

    def test_p0_is_the_minimum(self) -> None:
        assert percentile([5.0, 1.0, 9.0], 0) == 1.0

    def test_single_value(self) -> None:
        assert percentile([7.0], 50) == 7.0
        assert percentile([7.0], 95) == 7.0

    def test_empty(self) -> None:
        assert percentile([], 50) == 0.0

    def test_input_is_not_mutated(self) -> None:
        values = [3.0, 1.0, 2.0]
        percentile(values, 50)
        assert values == [3.0, 1.0, 2.0]

    def test_out_of_range_p_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="between 0 and 100"):
            percentile([1.0], 101)


class TestMean:
    def test_average(self) -> None:
        assert mean([1.0, 2.0, 3.0]) == 2.0

    def test_empty_is_zero(self) -> None:
        assert mean([]) == 0.0


class TestWorkedExample:
    """One end-to-end scenario with every number computed by hand."""

    RETRIEVED: ClassVar[list[str]] = ["w", "x", "gold1", "y", "gold2", "z"]
    RELEVANT: ClassVar[list[str]] = ["gold1", "gold2", "gold3"]

    def test_recall(self) -> None:
        assert recall_at_k(self.RETRIEVED, self.RELEVANT, 1) == 0.0
        assert recall_at_k(self.RETRIEVED, self.RELEVANT, 5) == pytest.approx(2 / 3)
        assert recall_at_k(self.RETRIEVED, self.RELEVANT, 10) == pytest.approx(2 / 3)

    def test_success(self) -> None:
        assert success_at_k(self.RETRIEVED, self.RELEVANT, 1) == 0.0
        assert success_at_k(self.RETRIEVED, self.RELEVANT, 5) == 1.0

    def test_mrr(self) -> None:
        assert reciprocal_rank(self.RETRIEVED, self.RELEVANT) == pytest.approx(1 / 3)

    def test_ndcg(self) -> None:
        # Hits at ranks 3 and 5; ideal puts all three at ranks 1, 2, 3.
        dcg = 1 / math.log2(4) + 1 / math.log2(6)
        ideal = 1 / math.log2(2) + 1 / math.log2(3) + 1 / math.log2(4)
        assert ndcg_at_k(self.RETRIEVED, self.RELEVANT, 10) == pytest.approx(dcg / ideal)
