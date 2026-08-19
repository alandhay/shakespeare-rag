"""Tests for the golden set, the builder, the harness and the report.

The harness is exercised against a scripted retriever rather than BM25, so the
aggregation can be checked against numbers worked out by hand. Testing it
through a real retriever would only prove the two agree, not that either is
right.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

import pytest

from conftest import make_chunk
from scriptrag.config import Config, EvalConfig
from scriptrag.eval.builder import SelectionError, build_query, parse_selection
from scriptrag.eval.golden import (
    GoldenQuery,
    GoldenSetError,
    QueryType,
    append_golden,
    counts_by_type,
    load_golden,
    make_query_id,
    validate,
)
from scriptrag.eval.harness import EvalHarness, EvalRun, metric_names
from scriptrag.eval.report import (
    LATEST_FILENAME,
    PER_QUERY_FILENAME,
    RESULTS_FILENAME,
    render_markdown,
    write_run,
)
from scriptrag.models import Chunk
from scriptrag.retrieve import Result, UnknownRetrieverError, build_retrievers


class ScriptedRetriever:
    """Returns a fixed ranking per query, so metrics can be predicted exactly."""

    def __init__(self, name: str, rankings: dict[str, list[str]]) -> None:
        self._name = name
        self._rankings = rankings
        self.calls = 0

    @property
    def name(self) -> str:
        return self._name

    def search(
        self, query: str, k: int = 10, filters: dict[str, Any] | None = None
    ) -> list[Result]:
        self.calls += 1
        ids = self._rankings.get(query, [])[:k]
        return [
            Result(
                chunk=make_chunk(chunk_id, f"text of {chunk_id}"),
                score=1.0 / rank,
                rank=rank,
                retriever=self._name,
            )
            for rank, chunk_id in enumerate(ids, start=1)
        ]


def same_ranking(queries: list[str], ids: list[str]) -> dict[str, list[str]]:
    """A ranking that is identical for every query, with no shared list."""
    return {query: list(ids) for query in queries}


def golden(query: str, qtype: str, ids: list[str]) -> GoldenQuery:
    return GoldenQuery(query=query, query_type=QueryType(qtype), relevant_chunk_ids=tuple(ids))


# ------------------------------------------------------------------ golden --


class TestQueryId:
    def test_is_readable_and_stable(self) -> None:
        assert make_query_id("the quality of mercy").startswith("the-quality-of-mercy-")
        assert make_query_id("a b") == make_query_id("a b")

    def test_differs_for_different_queries(self) -> None:
        assert make_query_id("one") != make_query_id("two")

    def test_long_queries_are_truncated_but_stay_unique(self) -> None:
        long_a = make_query_id("word " * 40 + "alpha")
        long_b = make_query_id("word " * 40 + "beta")
        assert len(long_a) < 60
        assert long_a != long_b


class TestGoldenQueryParsing:
    def test_minimal_valid_row(self) -> None:
        entry = GoldenQuery.from_dict(
            {"query": "q", "query_type": "lexical", "relevant_chunk_ids": ["a"]}
        )
        assert entry.query_type is QueryType.LEXICAL
        assert entry.relevant_chunk_ids == ("a",)
        assert entry.filters == {}

    def test_missing_query_is_rejected(self) -> None:
        with pytest.raises(GoldenSetError, match="missing a non-empty 'query'"):
            GoldenQuery.from_dict({"query_type": "lexical", "relevant_chunk_ids": ["a"]})

    def test_bad_query_type_is_rejected(self) -> None:
        with pytest.raises(GoldenSetError, match="query_type must be one of"):
            GoldenQuery.from_dict(
                {"query": "q", "query_type": "vibes", "relevant_chunk_ids": ["a"]}
            )

    def test_query_type_is_case_insensitive(self) -> None:
        entry = GoldenQuery.from_dict(
            {"query": "q", "query_type": "SEMANTIC", "relevant_chunk_ids": ["a"]}
        )
        assert entry.query_type is QueryType.SEMANTIC

    def test_a_query_with_no_answer_is_rejected(self) -> None:
        """It would average a guaranteed zero into every configuration."""
        with pytest.raises(GoldenSetError, match="no relevant_chunk_ids"):
            GoldenQuery.from_dict({"query": "q", "query_type": "lexical", "relevant_chunk_ids": []})

    def test_a_single_id_may_be_a_bare_string(self) -> None:
        entry = GoldenQuery.from_dict(
            {"query": "q", "query_type": "lexical", "relevant_chunk_ids": "a"}
        )
        assert entry.relevant_chunk_ids == ("a",)

    def test_duplicate_ids_are_collapsed(self) -> None:
        entry = GoldenQuery.from_dict(
            {"query": "q", "query_type": "lexical", "relevant_chunk_ids": ["a", "a", "b"]}
        )
        assert entry.relevant_chunk_ids == ("a", "b")

    def test_filters_must_be_an_object(self) -> None:
        with pytest.raises(GoldenSetError, match="filters must be an object"):
            GoldenQuery.from_dict(
                {
                    "query": "q",
                    "query_type": "lexical",
                    "relevant_chunk_ids": ["a"],
                    "filters": ["play"],
                }
            )

    def test_round_trips_through_a_dict(self) -> None:
        entry = GoldenQuery(
            query="q",
            query_type=QueryType.SEMANTIC,
            relevant_chunk_ids=("a", "b"),
            filters={"play": "Hamlet"},
            note="why",
        )
        assert GoldenQuery.from_dict(entry.to_dict()) == entry

    def test_optional_fields_are_omitted_when_empty(self) -> None:
        payload = golden("q", "lexical", ["a"]).to_dict()
        assert "filters" not in payload
        assert "note" not in payload


class TestGoldenFile:
    def test_append_then_load(self, tmp_path: Path) -> None:
        path = tmp_path / "golden.jsonl"
        append_golden(path, golden("first", "lexical", ["a"]))
        append_golden(path, golden("second", "semantic", ["b", "c"]))

        loaded = load_golden(path)
        assert [q.query for q in loaded] == ["first", "second"]
        assert loaded[1].relevant_chunk_ids == ("b", "c")

    def test_file_is_one_object_per_line(self, tmp_path: Path) -> None:
        path = tmp_path / "golden.jsonl"
        append_golden(path, golden("first", "lexical", ["a"]))
        append_golden(path, golden("second", "lexical", ["b"]))
        lines = path.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 2
        assert json.loads(lines[0])["query"] == "first"

    def test_appending_the_same_query_twice_is_refused(self, tmp_path: Path) -> None:
        """Two rows for one query would double-count it in the averages."""
        path = tmp_path / "golden.jsonl"
        append_golden(path, golden("first", "lexical", ["a"]))
        with pytest.raises(GoldenSetError, match="already in"):
            append_golden(path, golden("first", "lexical", ["b"]))

    def test_duplicate_lines_are_caught_on_load(self, tmp_path: Path) -> None:
        path = tmp_path / "golden.jsonl"
        row = json.dumps({"query": "q", "query_type": "lexical", "relevant_chunk_ids": ["a"]})
        path.write_text(f"{row}\n{row}\n", encoding="utf-8")
        with pytest.raises(GoldenSetError, match="duplicate query"):
            load_golden(path)

    def test_blank_lines_are_ignored(self, tmp_path: Path) -> None:
        path = tmp_path / "golden.jsonl"
        row = json.dumps({"query": "q", "query_type": "lexical", "relevant_chunk_ids": ["a"]})
        path.write_text(f"\n{row}\n\n", encoding="utf-8")
        assert len(load_golden(path)) == 1

    def test_malformed_json_names_the_line(self, tmp_path: Path) -> None:
        path = tmp_path / "golden.jsonl"
        path.write_text(
            '{"query": "ok", "query_type": "lexical", "relevant_chunk_ids": ["a"]}\n{not json\n',
            encoding="utf-8",
        )
        with pytest.raises(GoldenSetError, match="line 2"):
            load_golden(path)

    def test_missing_file_says_how_to_make_one(self, tmp_path: Path) -> None:
        with pytest.raises(GoldenSetError, match="golden add"):
            load_golden(tmp_path / "absent.jsonl")

    def test_counts_by_type(self, tmp_path: Path) -> None:
        queries = [
            golden("a", "lexical", ["x"]),
            golden("b", "lexical", ["y"]),
            golden("c", "semantic", ["z"]),
        ]
        assert counts_by_type(queries) == {"lexical": 2, "semantic": 1}


class TestValidate:
    def test_clean_golden_set_has_no_problems(self) -> None:
        assert validate([golden("a", "lexical", ["x"])], {"x", "y"}) == []

    def test_missing_chunk_is_reported(self) -> None:
        """These score zero forever and look like a retrieval failure."""
        problems = validate([golden("a", "lexical", ["gone"])], {"x"})
        assert len(problems) == 1
        assert problems[0].missing_chunk_ids == ("gone",)

    def test_only_the_missing_ids_are_listed(self) -> None:
        problems = validate([golden("a", "lexical", ["x", "gone"])], {"x"})
        assert problems[0].missing_chunk_ids == ("gone",)


# ----------------------------------------------------------------- builder --


class TestParseSelection:
    def test_single_numbers(self) -> None:
        assert parse_selection("1,3", 5) == (1, 3)

    def test_ranges(self) -> None:
        assert parse_selection("2-4", 5) == (2, 3, 4)

    def test_mixed(self) -> None:
        assert parse_selection("1,3-5", 5) == (1, 3, 4, 5)

    def test_whitespace_separated(self) -> None:
        assert parse_selection("1 3  5", 5) == (1, 3, 5)

    def test_duplicates_collapse_and_order_is_normalised(self) -> None:
        assert parse_selection("3,1,3", 5) == (1, 3)

    @pytest.mark.parametrize("text", ["", "none", "NONE", "no", "n", "skip", "-", "  "])
    def test_none_words(self, text: str) -> None:
        assert parse_selection(text, 5) == ()

    def test_out_of_range_is_an_error_not_a_clamp(self) -> None:
        """A typed 11 when ten were shown means something else was intended."""
        with pytest.raises(SelectionError, match="out of range"):
            parse_selection("11", 10)

    def test_zero_is_out_of_range(self) -> None:
        with pytest.raises(SelectionError, match="out of range"):
            parse_selection("0", 10)

    def test_backwards_range_is_an_error(self) -> None:
        with pytest.raises(SelectionError, match="backwards"):
            parse_selection("5-2", 10)

    def test_nonsense_is_an_error(self) -> None:
        with pytest.raises(SelectionError, match="could not read"):
            parse_selection("banana", 10)


class TestBuildQuery:
    def _results(self) -> list[Result]:
        return [
            Result(chunk=make_chunk(f"c{i}", "x"), score=1.0, rank=i, retriever="bm25")
            for i in range(1, 4)
        ]

    def test_maps_a_selection_to_chunk_ids(self) -> None:
        entry = build_query(
            query="q",
            query_type=QueryType.LEXICAL,
            results=self._results(),
            selection=(1, 3),
        )
        assert entry.relevant_chunk_ids == ("c1", "c3")

    def test_selection_is_one_based(self) -> None:
        """Off-by-one here would quietly mislabel every query."""
        entry = build_query(
            query="q", query_type=QueryType.LEXICAL, results=self._results(), selection=(1,)
        )
        assert entry.relevant_chunk_ids == ("c1",)

    def test_empty_selection_is_refused(self) -> None:
        with pytest.raises(SelectionError, match="no candidates were marked"):
            build_query(
                query="q", query_type=QueryType.LEXICAL, results=self._results(), selection=()
            )

    def test_filters_and_note_are_carried(self) -> None:
        entry = build_query(
            query="q",
            query_type=QueryType.SEMANTIC,
            results=self._results(),
            selection=(2,),
            filters={"play": "Hamlet"},
            note="because",
        )
        assert entry.filters == {"play": "Hamlet"}
        assert entry.note == "because"


# ---------------------------------------------------------------- registry --


class TestRegistry:
    def test_unknown_configuration_lists_the_known_ones(self) -> None:
        with pytest.raises(UnknownRetrieverError, match="Known: bm25"):
            build_retrievers(Config(), ["nonsense"])

    def test_an_unwrappable_arm_is_rejected(self) -> None:
        with pytest.raises(UnknownRetrieverError, match="cannot rerank"):
            build_retrievers(Config(), ["reranked-nonsense"])

    def test_reranking_the_reranker_is_rejected(self) -> None:
        with pytest.raises(UnknownRetrieverError, match="cannot rerank"):
            build_retrievers(Config(), ["reranked-reranked"])


# ----------------------------------------------------------------- harness --


def harness_config(tmp_path: Path) -> Config:
    return Config(
        eval=EvalConfig(
            k_values=(1, 5, 10),
            ndcg_k=10,
            results_dir=tmp_path / "results",
            latency_repeats=1,
        )
    )


class TestHarness:
    GOLDEN: ClassVar[list[GoldenQuery]] = [
        golden("lex one", "lexical", ["gold"]),
        golden("lex two", "lexical", ["gold"]),
        golden("sem one", "semantic", ["gold"]),
    ]

    def _harness(self, tmp_path: Path, rankings: dict[str, list[str]]) -> EvalHarness:
        return EvalHarness(
            harness_config(tmp_path),
            {"scripted": ScriptedRetriever("scripted", rankings)},
            list(self.GOLDEN),
            index_fingerprint="fp123",
            golden_path="golden.jsonl",
        )

    def test_perfect_retrieval_scores_one(self, tmp_path: Path) -> None:
        rankings = same_ranking(["lex one", "lex two", "sem one"], ["gold"])
        run = self._harness(tmp_path, rankings).run()

        overall = run.results[0].overall
        assert overall is not None
        assert overall.metrics["recall@1"] == pytest.approx(1.0)
        assert overall.metrics["mrr"] == pytest.approx(1.0)
        assert overall.metrics["ndcg@10"] == pytest.approx(1.0)

    def test_total_failure_scores_zero(self, tmp_path: Path) -> None:
        rankings = same_ranking(["lex one", "lex two", "sem one"], ["other"])
        run = self._harness(tmp_path, rankings).run()

        overall = run.results[0].overall
        assert overall is not None
        assert all(value == 0.0 for value in overall.metrics.values())

    def test_breakdown_by_query_type(self, tmp_path: Path) -> None:
        """The split the whole project exists to measure."""
        rankings = {
            "lex one": ["gold"],
            "lex two": ["gold"],
            "sem one": ["other", "other2", "gold"],
        }
        run = self._harness(tmp_path, rankings).run()
        result = run.results[0]

        assert result.by_type["lexical"].n_queries == 2
        assert result.by_type["semantic"].n_queries == 1
        assert result.by_type["lexical"].metrics["mrr"] == pytest.approx(1.0)
        assert result.by_type["semantic"].metrics["mrr"] == pytest.approx(1 / 3)

    def test_overall_averages_across_types(self, tmp_path: Path) -> None:
        rankings = {
            "lex one": ["gold"],
            "lex two": ["gold"],
            "sem one": ["other", "other2", "gold"],
        }
        run = self._harness(tmp_path, rankings).run()
        overall = run.results[0].overall
        assert overall is not None
        assert overall.metrics["mrr"] == pytest.approx((1.0 + 1.0 + 1 / 3) / 3)

    def test_retrieves_once_per_query_at_the_deepest_k(self, tmp_path: Path) -> None:
        """Separate searches per depth would let a retriever disagree with itself."""
        retriever = ScriptedRetriever(
            "scripted", same_ranking(["lex one", "lex two", "sem one"], ["gold"])
        )
        EvalHarness(
            harness_config(tmp_path),
            {"scripted": retriever},
            list(self.GOLDEN),
            index_fingerprint="fp",
            golden_path="g",
        ).run()
        assert retriever.calls == len(self.GOLDEN)

    def test_first_relevant_rank_is_recorded(self, tmp_path: Path) -> None:
        rankings = {
            "lex one": ["a", "b", "gold"],
            "lex two": ["gold"],
            "sem one": ["nope"],
        }
        run = self._harness(tmp_path, rankings).run()
        by_query = {o.query: o.first_relevant_rank for o in run.results[0].outcomes}
        assert by_query["lex one"] == 3
        assert by_query["lex two"] == 1
        assert by_query["sem one"] is None

    def test_provenance_records_what_produced_the_numbers(self, tmp_path: Path) -> None:
        run = self._harness(tmp_path, {}).run()
        provenance = run.provenance
        assert provenance["index_fingerprint"] == "fp123"
        assert provenance["n_golden_queries"] == 3
        assert provenance["retrieval_depth"] == 10
        assert provenance["seed"] == harness_config(tmp_path).eval.seed
        assert "chunking" in provenance
        assert provenance["configurations"] == ["scripted"]

    def test_run_id_carries_the_fingerprint(self, tmp_path: Path) -> None:
        """Results from different corpora must not be confusable."""
        assert self._harness(tmp_path, {}).run().run_id.endswith("fp123")

    def test_latency_is_recorded_per_query(self, tmp_path: Path) -> None:
        run = self._harness(
            tmp_path, same_ranking(["lex one", "lex two", "sem one"], ["gold"])
        ).run()
        assert all(o.latency_ms >= 0.0 for o in run.results[0].outcomes)
        overall = run.results[0].overall
        assert overall is not None
        assert overall.latency_p95_ms >= overall.latency_p50_ms

    def test_an_empty_golden_set_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="golden set is empty"):
            EvalHarness(
                harness_config(tmp_path),
                {"scripted": ScriptedRetriever("scripted", {})},
                [],
                index_fingerprint="fp",
                golden_path="g",
            )

    def test_no_configurations_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="no retrieval configurations"):
            EvalHarness(
                harness_config(tmp_path),
                {},
                list(self.GOLDEN),
                index_fingerprint="fp",
                golden_path="g",
            )

    def test_two_configurations_are_scored_on_identical_terms(self, tmp_path: Path) -> None:
        good = ScriptedRetriever("good", same_ranking(["lex one", "lex two", "sem one"], ["gold"]))
        bad = ScriptedRetriever("bad", same_ranking(["lex one", "lex two", "sem one"], ["other"]))
        run = EvalHarness(
            harness_config(tmp_path),
            {"good": good, "bad": bad},
            list(self.GOLDEN),
            index_fingerprint="fp",
            golden_path="g",
        ).run()

        assert [r.retriever for r in run.results] == ["good", "bad"]
        assert len(run.results[0].outcomes) == len(run.results[1].outcomes)
        assert run.results[0].overall.metrics["mrr"] == 1.0  # type: ignore[union-attr]
        assert run.results[1].overall.metrics["mrr"] == 0.0  # type: ignore[union-attr]


class TestMetricNames:
    def test_column_order_is_stable(self) -> None:
        assert metric_names((1, 5), 10) == [
            "recall@1",
            "recall@5",
            "success@1",
            "success@5",
            "mrr",
            "ndcg@10",
        ]


# ------------------------------------------------------------------ report --


class TestReport:
    def _run(self, tmp_path: Path) -> EvalRun:
        return EvalHarness(
            harness_config(tmp_path),
            {"scripted": ScriptedRetriever("scripted", {"lex one": ["gold"]})},
            [golden("lex one", "lexical", ["gold"]), golden("sem one", "semantic", ["gold"])],
            index_fingerprint="fp123",
            golden_path="golden.jsonl",
        ).run()

    def test_markdown_contains_the_table_and_provenance(self, tmp_path: Path) -> None:
        markdown = render_markdown(self._run(tmp_path), (1, 5, 10), 10)
        assert "| configuration |" in markdown
        assert "scripted" in markdown
        assert "fp123" in markdown
        assert "## Provenance" in markdown

    def test_markdown_breaks_down_by_query_type(self, tmp_path: Path) -> None:
        markdown = render_markdown(self._run(tmp_path), (1, 5, 10), 10)
        assert "## Lexical queries" in markdown
        assert "## Semantic queries" in markdown

    def test_markdown_lists_queries_that_found_nothing(self, tmp_path: Path) -> None:
        """Averages hide the interesting cases; this is where to look first."""
        markdown = render_markdown(self._run(tmp_path), (1, 5, 10), 10)
        assert "no relevant chunk retrieved" in markdown
        assert "sem one" in markdown

    def test_write_run_produces_both_artefacts(self, tmp_path: Path) -> None:
        run = self._run(tmp_path)
        run_dir = write_run(run, tmp_path / "results", k_values=(1, 5, 10), ndcg_k=10)

        assert (run_dir / RESULTS_FILENAME).is_file()
        assert (run_dir / PER_QUERY_FILENAME).is_file()
        assert (tmp_path / "results" / LATEST_FILENAME).is_file()

    def test_per_query_json_is_inspectable(self, tmp_path: Path) -> None:
        run = self._run(tmp_path)
        run_dir = write_run(run, tmp_path / "results", k_values=(1, 5, 10), ndcg_k=10)

        payload = json.loads((run_dir / PER_QUERY_FILENAME).read_text(encoding="utf-8"))
        assert payload["provenance"]["index_fingerprint"] == "fp123"
        queries = payload["configurations"][0]["queries"]
        assert {q["query"] for q in queries} == {"lex one", "sem one"}
        assert "retrieved_chunk_ids" in queries[0]

    def test_run_directory_is_named_for_the_fingerprint(self, tmp_path: Path) -> None:
        run = self._run(tmp_path)
        run_dir = write_run(run, tmp_path / "results", k_values=(1, 5, 10), ndcg_k=10)
        assert run_dir.name.endswith("fp123")


class TestChunkFactoryIsSane:
    """Guards the shared test helper the harness tests lean on."""

    def test_make_chunk_produces_a_chunk(self) -> None:
        chunk = make_chunk("id", "text")
        assert isinstance(chunk, Chunk)
        assert chunk.chunk_id == "id"
