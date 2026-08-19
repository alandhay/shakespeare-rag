"""CLI-level tests.

These cover the contract the CLI actually owes a caller: exit codes, and the
shape of ``--json`` output. Rendering of the rich tables is not asserted on --
it is presentation, and pinning it would make every cosmetic change a test
failure.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from conftest import write_script
from scriptrag.cli import app
from scriptrag.config import get_config

runner = CliRunner()

PLAY = """*** START OF THE PROJECT GUTENBERG EBOOK A PLAY ***

A PLAY
Contents
ACT I
Scene I. A hall

ACT II
Scene I. Another hall
Dramatis Personae
FIRST LORD, a lord
SECOND LORD, another

ACT I.
SCENE I. A hall.
Enter First Lord and Second Lord.

FIRST LORD.
What news, my liege?

SECOND LORD.
None that I would repeat.

FIRST LORD.
Then keep it to yourself.

[Exeunt.]

ACT II.
SCENE I. Another hall.
Enter First Lord.

FIRST LORD.
Alone again.

SECOND LORD.
Not quite.

FIRST LORD.
Then stay a while.

[Exeunt.]

*** END OF THE PROJECT GUTENBERG EBOOK A PLAY ***
"""


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Point the CLI at a temp corpus and cache via the environment."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    monkeypatch.setenv("SCRIPTRAG_SOURCE__LOCAL_DIR", str(corpus))
    monkeypatch.setenv("SCRIPTRAG_CACHE__DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("SCRIPTRAG_INGEST__MIN_CHARS", "10")
    monkeypatch.setenv("SCRIPTRAG_INGEST__MIN_WORK_CHARS", "10")
    return corpus


class TestConfigCommand:
    def test_prints_valid_json(self) -> None:
        result = runner.invoke(app, ["config"])
        assert result.exit_code == 0
        assert "source" in result.stdout


class TestIngestCommand:
    def test_succeeds_on_a_good_corpus(self, env: Path) -> None:
        write_script(env, "play.txt", PLAY)
        result = runner.invoke(app, ["ingest"])
        assert result.exit_code == 0

    def test_json_output_is_parseable(self, env: Path) -> None:
        write_script(env, "play.txt", PLAY)
        result = runner.invoke(app, ["ingest", "--json"])
        assert result.exit_code == 0

        payload = json.loads(result.stdout)
        assert payload["listed"] == 1
        assert payload["works_ingested"] == 1
        assert payload["file_coverage"] == 1.0
        assert payload["documents"][0]["work_kind"] == "play"

    def test_empty_source_is_not_an_error(self, env: Path) -> None:
        """Nothing listed is a legitimate state, not a failure."""
        result = runner.invoke(app, ["ingest"])
        assert result.exit_code == 0

    def test_listed_but_nothing_ingested_exits_nonzero(self, env: Path) -> None:
        """A corpus that yields no documents must fail loudly, not quietly."""
        write_script(env, "junk.txt", "x")
        result = runner.invoke(app, ["ingest"])
        assert result.exit_code == 1

    def test_missing_source_directory_exits_two(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv("SCRIPTRAG_SOURCE__LOCAL_DIR", str(tmp_path / "absent"))
        result = runner.invoke(app, ["ingest"])
        assert result.exit_code == 2
        assert "Source error" in result.stdout

    def test_limit_is_respected(self, env: Path) -> None:
        for name in ("a.txt", "b.txt", "c.txt"):
            write_script(env, name, PLAY)
        result = runner.invoke(app, ["ingest", "--json", "--limit", "2"])
        assert json.loads(result.stdout)["listed"] == 2


class TestCacheClearCommand:
    def test_reports_what_it_removed(self, env: Path) -> None:
        write_script(env, "play.txt", PLAY)
        runner.invoke(app, ["ingest"])
        result = runner.invoke(app, ["cache-clear"])
        assert result.exit_code == 0
        assert "1" in result.stdout


class TestExportWorksCommand:
    def test_writes_files_and_manifest(self, env: Path, tmp_path: Path) -> None:
        write_script(env, "play.txt", PLAY)
        out = tmp_path / "works"
        result = runner.invoke(app, ["export-works", "--input", str(env), "--out", str(out)])
        assert result.exit_code == 0
        assert len(list(out.glob("*.txt"))) == 1
        assert (out / "manifest.json").is_file()

    def test_exported_files_can_be_ingested_back(
        self, env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The whole point of the export: the output is a usable corpus."""
        write_script(env, "play.txt", PLAY)
        out = tmp_path / "works"
        runner.invoke(app, ["export-works", "--input", str(env), "--out", str(out)])

        monkeypatch.setenv("SCRIPTRAG_SOURCE__LOCAL_DIR", str(out))
        result = runner.invoke(app, ["ingest", "--json"])
        payload = json.loads(result.stdout)
        assert payload["works_ingested"] == 1
        assert payload["containers_split"] == 0

    def test_output_under_input_is_not_re_ingested(self, env: Path) -> None:
        """A second run must not treat its own output as more source files."""
        write_script(env, "play.txt", PLAY)
        out = env / "works"
        runner.invoke(app, ["export-works", "--input", str(env), "--out", str(out)])
        result = runner.invoke(app, ["export-works", "--input", str(env), "--out", str(out)])

        assert result.exit_code == 0
        assert len(list(out.glob("*.txt"))) == 1

    def test_empty_input_exits_nonzero(self, env: Path) -> None:
        result = runner.invoke(app, ["export-works", "--input", str(env)])
        assert result.exit_code == 1
        assert "Nothing to export" in result.stdout

    def test_missing_input_directory_exits_two(self, env: Path, tmp_path: Path) -> None:
        result = runner.invoke(app, ["export-works", "--input", str(tmp_path / "absent")])
        assert result.exit_code == 2


class TestChunkCommand:
    def test_reports_parse_statistics(self, env: Path) -> None:
        write_script(env, "play.txt", PLAY)
        result = runner.invoke(app, ["chunk", "--samples", "0"])
        assert result.exit_code == 0
        assert "Parse statistics" in result.stdout

    def test_json_output_carries_chunk_metadata(self, env: Path) -> None:
        write_script(env, "play.txt", PLAY)
        result = runner.invoke(app, ["chunk", "--json"])
        assert result.exit_code == 0

        chunks = json.loads(result.stdout)
        assert chunks
        first = chunks[0]
        assert first["act"] == "ACT I"
        assert first["scene"] == "SCENE I"
        assert first["play"] == "A PLAY"
        assert first["char_end"] > first["char_start"]
        assert "text" in first

    def test_play_filter_narrows_the_corpus(self, env: Path) -> None:
        write_script(env, "one.txt", PLAY)
        write_script(env, "two.txt", PLAY.replace("A PLAY", "ANOTHER PLAY"))
        result = runner.invoke(app, ["chunk", "--json", "--play", "another"])
        assert {c["play"] for c in json.loads(result.stdout)} == {"ANOTHER PLAY"}

    def test_unknown_play_filter_exits_nonzero(self, env: Path) -> None:
        write_script(env, "play.txt", PLAY)
        result = runner.invoke(app, ["chunk", "--play", "nonexistent"])
        assert result.exit_code == 1
        assert "No work matches" in result.stdout

    def test_a_play_that_fails_to_parse_exits_nonzero(self, env: Path) -> None:
        """A parse failure is a defect, not a warning to scroll past.

        Act headings with no scenes beneath them: classified as a play, but
        with no structure the chunker is willing to claim. Prose with no act
        headings at all would instead be classified a poem, which is a success.
        """
        unparseable = (
            "A BROKEN PLAY\n\nACT I\nSome prose that is not a scene.\n\n"
            "ACT II\nMore prose, still not a scene.\n" + ("Filler line.\n" * 40)
        )
        write_script(env, "broken.txt", unparseable)
        result = runner.invoke(app, ["chunk", "--samples", "0"])
        assert result.exit_code == 1
        assert "FAILED to parse" in result.stdout


@pytest.fixture
def built(env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A corpus with a built index, wired entirely to temp directories.

    Three works, not one. BM25 gives a term appearing in every document an IDF
    of zero, so a two-chunk index scores everything zero and every search test
    would vacuously pass on an empty result list.
    """
    write_script(env, "one.txt", PLAY)
    write_script(env, "two.txt", PLAY.replace("A PLAY", "ANOTHER PLAY"))
    write_script(env, "three.txt", PLAY.replace("A PLAY", "A THIRD PLAY"))
    monkeypatch.setenv("SCRIPTRAG_INDEX__DIR", str(tmp_path / "index"))
    assert runner.invoke(app, ["index"]).exit_code == 0
    return env


class TestIndexCommand:
    def test_builds_and_reports(
        self, env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        write_script(env, "play.txt", PLAY)
        monkeypatch.setenv("SCRIPTRAG_INDEX__DIR", str(tmp_path / "index"))

        result = runner.invoke(app, ["index"])
        assert result.exit_code == 0
        assert "rebuilt" in result.stdout
        assert (tmp_path / "index" / "chunks.jsonl").is_file()
        assert (tmp_path / "index" / "bm25.pkl").is_file()

    def test_second_run_skips(self, built: Path) -> None:
        result = runner.invoke(app, ["index"])
        assert result.exit_code == 0
        assert "skipped" in result.stdout

    def test_force_rebuilds(self, built: Path) -> None:
        result = runner.invoke(app, ["index", "--force"])
        assert result.exit_code == 0
        assert "rebuilt" in result.stdout

    def test_a_changed_corpus_is_rebuilt_and_visible_in_search(self, built: Path) -> None:
        """Search reads the index, so a corpus edit only lands once reindexed."""
        before = json.loads(runner.invoke(app, ["search", "liege", "--json"]).stdout)
        assert before

        write_script(built, "one.txt", PLAY.replace("liege", "sovereign"))
        assert "rebuilt" in runner.invoke(app, ["index"]).stdout

        after = json.loads(runner.invoke(app, ["search", "sovereign", "--json"]).stdout)
        assert after
        assert "sovereign" in after[0]["text"]


class TestSearchCommand:
    def test_finds_a_known_line(self, built: Path) -> None:
        result = runner.invoke(app, ["search", "liege", "--json"])
        assert result.exit_code == 0

        hits = json.loads(result.stdout)
        assert hits
        assert "liege" in hits[0]["text"]
        assert hits[0]["rank"] == 1
        # The score may legitimately be zero: "liege" occurs in half of this
        # tiny corpus, which is exactly where BM25's classic IDF vanishes.
        assert hits[0]["score"] >= 0

    def test_results_are_ranked_from_one(self, built: Path) -> None:
        hits = json.loads(runner.invoke(app, ["search", "liege", "--json"]).stdout)
        assert [h["rank"] for h in hits] == list(range(1, len(hits) + 1))

    def test_k_limits_results(self, built: Path) -> None:
        hits = json.loads(runner.invoke(app, ["search", "liege", "-k", "1", "--json"]).stdout)
        assert len(hits) == 1

    def test_play_filter(self, built: Path) -> None:
        hits = json.loads(
            runner.invoke(app, ["search", "liege", "--play", "ANOTHER", "--json"]).stdout
        )
        assert hits
        assert all(h["play"] == "ANOTHER PLAY" for h in hits)

    def test_act_filter(self, built: Path) -> None:
        hits = json.loads(runner.invoke(app, ["search", "liege", "--act", "I", "--json"]).stdout)
        assert hits
        assert all(h["act"] == "ACT I" for h in hits)

    def test_character_filter(self, built: Path) -> None:
        hits = json.loads(
            runner.invoke(app, ["search", "liege", "-c", "FIRST LORD", "--json"]).stdout
        )
        assert hits
        assert all("FIRST LORD" in h["characters_present"] for h in hits)

    def test_filter_excluding_everything_returns_nothing(self, built: Path) -> None:
        hits = json.loads(
            runner.invoke(app, ["search", "liege", "--play", "Macbeth", "--json"]).stdout
        )
        assert hits == []

    def test_no_hits_is_not_an_error(self, built: Path) -> None:
        result = runner.invoke(app, ["search", "chromodynamics"])
        assert result.exit_code == 0
        assert "No matching chunks" in result.stdout

    def test_unknown_filter_key_would_exit_two(self, built: Path) -> None:
        """The CLI only exposes known keys, so this guards the library path."""
        from scriptrag.retrieve import ChunkFilter, FilterError

        with pytest.raises(FilterError):
            ChunkFilter.from_dict({"nonsense": "x"})

    def test_searching_without_an_index_exits_two(
        self, env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A missing index must say so, not answer from nothing."""
        monkeypatch.setenv("SCRIPTRAG_INDEX__DIR", str(tmp_path / "absent"))
        result = runner.invoke(app, ["search", "mercy"])
        assert result.exit_code == 2
        assert "Index error" in result.stdout


@pytest.fixture
def evaluable(built: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An index plus a golden file that points at real chunks in it."""
    chunk_ids = [
        json.loads(line)["chunk_id"]
        for line in (tmp_path / "index" / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    golden = tmp_path / "golden.jsonl"
    rows = [
        {"query": "liege", "query_type": "lexical", "relevant_chunk_ids": [chunk_ids[0]]},
        {"query": "alone again", "query_type": "semantic", "relevant_chunk_ids": [chunk_ids[1]]},
    ]
    golden.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8", newline="\n"
    )
    monkeypatch.setenv("SCRIPTRAG_EVAL__GOLDEN_PATH", str(golden))
    monkeypatch.setenv("SCRIPTRAG_EVAL__RESULTS_DIR", str(tmp_path / "results"))
    # `built` already resolved the config, and it is cached process-wide.
    get_config.cache_clear()
    return golden


class TestGoldenCommands:
    def test_add_non_interactively(self, built: Path, tmp_path: Path) -> None:
        golden = tmp_path / "golden.jsonl"
        result = runner.invoke(
            app,
            ["golden", "add", "liege", "--type", "lexical", "-r", "1", "--golden", str(golden)],
        )
        assert result.exit_code == 0

        rows = [json.loads(line) for line in golden.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 1
        assert rows[0]["query_type"] == "lexical"
        assert len(rows[0]["relevant_chunk_ids"]) == 1

    def test_add_accepts_a_range(self, built: Path, tmp_path: Path) -> None:
        golden = tmp_path / "golden.jsonl"
        runner.invoke(app, ["golden", "add", "liege", "-r", "1-2", "--golden", str(golden)])
        rows = [json.loads(line) for line in golden.read_text(encoding="utf-8").splitlines()]
        assert len(rows[0]["relevant_chunk_ids"]) == 2

    def test_add_with_none_selected_is_refused(self, built: Path, tmp_path: Path) -> None:
        """A query with no answer would average a guaranteed zero into the run."""
        golden = tmp_path / "golden.jsonl"
        result = runner.invoke(
            app, ["golden", "add", "liege", "-r", "none", "--golden", str(golden)]
        )
        assert result.exit_code == 1
        assert not golden.exists()

    def test_add_rejects_an_out_of_range_selection(self, built: Path, tmp_path: Path) -> None:
        golden = tmp_path / "golden.jsonl"
        result = runner.invoke(app, ["golden", "add", "liege", "-r", "99", "--golden", str(golden)])
        assert result.exit_code == 1
        assert "out of range" in result.stdout

    def test_add_refuses_a_duplicate_query(self, built: Path, tmp_path: Path) -> None:
        golden = tmp_path / "golden.jsonl"
        runner.invoke(app, ["golden", "add", "liege", "-r", "1", "--golden", str(golden)])
        result = runner.invoke(app, ["golden", "add", "liege", "-r", "2", "--golden", str(golden)])
        assert result.exit_code == 1
        assert "already in" in result.stdout

    def test_add_with_no_candidates_exits_nonzero(self, built: Path, tmp_path: Path) -> None:
        golden = tmp_path / "golden.jsonl"
        result = runner.invoke(
            app, ["golden", "add", "chromodynamics", "-r", "1", "--golden", str(golden)]
        )
        assert result.exit_code == 1
        assert "No candidates" in result.stdout

    def test_add_prompts_when_no_selection_is_given(self, built: Path, tmp_path: Path) -> None:
        golden = tmp_path / "golden.jsonl"
        result = runner.invoke(
            app, ["golden", "add", "liege", "--golden", str(golden)], input="1\n"
        )
        assert result.exit_code == 0
        assert golden.is_file()

    def test_list_shows_the_set(self, evaluable: Path) -> None:
        result = runner.invoke(app, ["golden", "list"])
        assert result.exit_code == 0
        assert "2 queries" in result.stdout

    def test_validate_passes_on_a_clean_set(self, evaluable: Path) -> None:
        result = runner.invoke(app, ["golden", "validate"])
        assert result.exit_code == 0
        assert "OK" in result.stdout

    def test_validate_catches_a_stale_chunk_id(self, evaluable: Path) -> None:
        """A stale id scores zero forever and looks like a retrieval failure."""
        evaluable.write_text(
            json.dumps(
                {"query": "q", "query_type": "lexical", "relevant_chunk_ids": ["no-such-chunk"]}
            )
            + "\n",
            encoding="utf-8",
        )
        result = runner.invoke(app, ["golden", "validate"])
        assert result.exit_code == 1
        assert "no-such-chunk" in result.stdout

    def test_list_reports_a_malformed_file_clearly(self, built: Path, tmp_path: Path) -> None:
        bad = tmp_path / "bad.jsonl"
        bad.write_text("{not json\n", encoding="utf-8")
        result = runner.invoke(app, ["golden", "list", "--golden", str(bad)])
        assert result.exit_code == 2
        assert "line 1" in result.stdout


class TestEvalCommand:
    def test_runs_and_writes_both_artefacts(self, evaluable: Path, tmp_path: Path) -> None:
        result = runner.invoke(app, ["eval"])
        assert result.exit_code == 0

        runs = list((tmp_path / "results").glob("*/"))
        assert len(runs) == 1
        assert (runs[0] / "results.md").is_file()
        assert (runs[0] / "per_query.json").is_file()
        assert (tmp_path / "results" / "latest.md").is_file()

    def test_results_break_down_by_query_type(self, evaluable: Path, tmp_path: Path) -> None:
        runner.invoke(app, ["eval"])
        markdown = (tmp_path / "results" / "latest.md").read_text(encoding="utf-8")
        assert "## Lexical queries" in markdown
        assert "## Semantic queries" in markdown

    def test_per_query_json_records_provenance(self, evaluable: Path, tmp_path: Path) -> None:
        runner.invoke(app, ["eval"])
        run_dir = next(iter((tmp_path / "results").glob("2*")))
        payload = json.loads((run_dir / "per_query.json").read_text(encoding="utf-8"))

        provenance = payload["provenance"]
        assert provenance["n_golden_queries"] == 2
        assert provenance["configurations"] == ["bm25"]
        assert provenance["index_fingerprint"]
        assert "chunking" in provenance

    def test_refuses_to_run_with_a_stale_golden_id(self, evaluable: Path, tmp_path: Path) -> None:
        """Running anyway would bias every configuration downward, silently."""
        evaluable.write_text(
            json.dumps(
                {"query": "q", "query_type": "lexical", "relevant_chunk_ids": ["no-such-chunk"]}
            )
            + "\n",
            encoding="utf-8",
        )
        result = runner.invoke(app, ["eval"])
        assert result.exit_code == 2
        assert "not in the index" in result.stdout
        assert not list((tmp_path / "results").glob("2*"))

    def test_an_unknown_configuration_lists_the_known_ones(self, evaluable: Path) -> None:
        result = runner.invoke(app, ["eval", "-C", "nonsense"])
        assert result.exit_code == 2
        # Whitespace-collapsed: rich wraps to the terminal width, so the
        # phrase can straddle a newline.
        assert "Known: bm25" in " ".join(result.stdout.split())

    def test_a_missing_vector_index_is_reported_not_fatal(self, evaluable: Path) -> None:
        """Without --dense there are no vectors; evaluate BM25 and say so."""
        result = runner.invoke(app, ["eval"])
        assert result.exit_code == 0
        assert "Skipping dense" in result.stdout

    def test_missing_golden_set_exits_two(
        self, built: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("SCRIPTRAG_EVAL__GOLDEN_PATH", str(tmp_path / "absent.jsonl"))
        get_config.cache_clear()
        result = runner.invoke(app, ["eval"])
        assert result.exit_code == 2
        assert "golden add" in result.stdout


class TestGoldenAddCandidateSources:
    """The builder draws from every built arm, not just BM25.

    Labelling a semantic query from BM25's candidates alone means the right
    answer may never appear, so it never gets marked relevant -- and then every
    configuration looks worse than it is on that query. The bias is not
    symmetric, which is why this is worth its own tests.
    """

    def test_defaults_to_every_built_configuration(self, built: Path, tmp_path: Path) -> None:
        golden = tmp_path / "golden.jsonl"
        result = runner.invoke(app, ["golden", "add", "liege", "-r", "1", "--golden", str(golden)])
        assert result.exit_code == 0
        # Only BM25 is built in this fixture, so that is what it should say.
        assert "candidates from: bm25" in result.stdout

    def test_an_explicit_configuration_is_honoured(self, built: Path, tmp_path: Path) -> None:
        golden = tmp_path / "golden.jsonl"
        result = runner.invoke(
            app,
            ["golden", "add", "liege", "-u", "bm25", "-r", "1", "--golden", str(golden)],
        )
        assert result.exit_code == 0
        assert json.loads(golden.read_text(encoding="utf-8"))["relevant_chunk_ids"]

    def test_an_unknown_configuration_is_rejected(self, built: Path, tmp_path: Path) -> None:
        result = runner.invoke(
            app,
            [
                "golden",
                "add",
                "liege",
                "-u",
                "nonsense",
                "-r",
                "1",
                "--golden",
                str(tmp_path / "g.jsonl"),
            ],
        )
        assert result.exit_code == 2
        assert "Known: bm25" in " ".join(result.stdout.split())

    def test_unavailable_configurations_are_reported_not_fatal(
        self, built: Path, tmp_path: Path
    ) -> None:
        """Dense is not built in this fixture; say so and carry on with BM25."""
        golden = tmp_path / "golden.jsonl"
        result = runner.invoke(app, ["golden", "add", "liege", "-r", "1", "--golden", str(golden)])
        assert result.exit_code == 0
        assert "not drawing from dense" in result.stdout

    def test_candidates_show_which_arm_found_them(self, built: Path, tmp_path: Path) -> None:
        result = runner.invoke(
            app,
            ["golden", "add", "liege", "-r", "none", "--golden", str(tmp_path / "g.jsonl")],
        )
        # `-r none` abandons, but the candidate list is still rendered.
        assert "bm25" in result.stdout
