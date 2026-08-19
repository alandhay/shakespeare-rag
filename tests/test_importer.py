"""Tests for importing an externally-authored query list.

The importer is the quality gate on ground truth: a misremembered line or a
phrase common to several passages must be rejected here, because a wrong golden
label looks like a retrieval failure forever.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from conftest import make_chunk
from scriptrag.eval.golden import GoldenSetError, QueryType
from scriptrag.eval.importer import Candidate, read_candidates, resolve, summarise
from scriptrag.models import Chunk

MERCY = "The quality of mercy is not strain’d"
TOMORROW = "Tomorrow, and tomorrow, and tomorrow"


def corpus() -> list[Chunk]:
    return [
        make_chunk(
            "mercy",
            f"PORTIA.\n{MERCY},\nIt droppeth as the gentle rain.",
            play="THE MERCHANT OF VENICE",
            act="ACT IV",
        ),
        make_chunk(
            "macbeth",
            f"MACBETH.\n{TOMORROW},\nCreeps in this petty pace.",
            play="THE TRAGEDY OF MACBETH",
            act="ACT V",
        ),
        make_chunk("common-a", "FIRST LORD.\nWhat news, my liege? One here.", play="A"),
        make_chunk("common-b", "SECOND LORD.\nWhat news, my liege? Another.", play="B"),
    ]


def candidate(**overrides: Any) -> Candidate:
    payload: dict[str, Any] = {
        "query": "the quality of mercy",
        "query_type": "lexical",
        # A straight apostrophe, as a person would type it.
        "locators": ["The quality of mercy is not strain'd"],
    }
    payload.update(overrides)
    return Candidate.from_dict(payload)


class TestCandidateParsing:
    def test_minimal_row(self) -> None:
        entry = candidate()
        assert entry.query_type is QueryType.LEXICAL
        assert len(entry.locators) == 1

    def test_a_single_locator_may_be_a_bare_string(self) -> None:
        assert candidate(locators="a phrase long enough").locators == ("a phrase long enough",)

    def test_the_singular_key_is_accepted(self) -> None:
        entry = Candidate.from_dict(
            {"query": "q", "query_type": "lexical", "locator": "a phrase long enough"}
        )
        assert entry.locators == ("a phrase long enough",)

    def test_a_query_with_no_locators_is_rejected(self) -> None:
        with pytest.raises(GoldenSetError, match="no locators"):
            Candidate.from_dict({"query": "q", "query_type": "lexical", "locators": []})

    def test_a_bad_query_type_is_rejected(self) -> None:
        with pytest.raises(GoldenSetError, match="query_type must be"):
            Candidate.from_dict(
                {"query": "q", "query_type": "vibes", "locators": ["xxxxxxxxxxxxxx"]}
            )


class TestResolve:
    def test_a_good_locator_resolves(self) -> None:
        [resolution] = resolve([candidate()], corpus())
        assert resolution.ok
        assert resolution.chunk_ids == ["mercy"]

    def test_typographic_apostrophes_match_typed_ones(self) -> None:
        """The corpus holds U+2019; an author types U+0027. Rejecting over that
        would throw away perfectly good queries on a typographic detail."""
        assert resolve([candidate()], corpus())[0].ok

    def test_a_misremembered_line_is_rejected(self) -> None:
        [resolution] = resolve(
            [candidate(locators=["To be or not to be that is the conundrum"])], corpus()
        )
        assert not resolution.ok
        assert "appears nowhere" in resolution.problems[0]

    def test_an_ambiguous_locator_is_rejected(self) -> None:
        """It cannot identify a passage, so it cannot be ground truth."""
        [resolution] = resolve([candidate(locators=["What news, my liege?"])], corpus())
        assert not resolution.ok
        assert "matches 2 passages" in resolution.problems[0]

    def test_a_too_short_locator_is_rejected(self) -> None:
        [resolution] = resolve([candidate(locators=["mercy"])], corpus())
        assert not resolution.ok
        assert "too short" in resolution.problems[0]

    def test_several_locators_give_several_answers(self) -> None:
        [resolution] = resolve([candidate(locators=[MERCY, "Creeps in this petty pace"])], corpus())
        assert resolution.chunk_ids == ["mercy", "macbeth"]

    def test_duplicate_locators_collapse(self) -> None:
        [resolution] = resolve(
            [candidate(locators=[MERCY, "It droppeth as the gentle rain"])], corpus()
        )
        assert resolution.chunk_ids == ["mercy"]

    def test_a_wrong_play_warns_but_still_imports(self) -> None:
        """The locator is the authority; the stated play is a cross-check."""
        [resolution] = resolve([candidate(locators=[TOMORROW], work="KING LEAR")], corpus())
        assert resolution.ok
        assert "KING LEAR" in resolution.warnings[0]

    def test_a_matching_play_does_not_warn(self) -> None:
        assert resolve([candidate(work="THE MERCHANT OF VENICE")], corpus())[0].warnings == []

    def test_one_bad_locator_rejects_the_query(self) -> None:
        [resolution] = resolve([candidate(locators=[MERCY, "a line that is not real"])], corpus())
        assert not resolution.ok
        # Kept anyway, so --allow-partial has something to work with.
        assert resolution.chunk_ids == ["mercy"]

    def test_conversion_to_a_golden_query(self) -> None:
        golden = resolve([candidate(note="why")], corpus())[0].to_golden()
        assert golden.relevant_chunk_ids == ("mercy",)
        assert golden.note == "why"


class TestReadCandidates:
    def _row(self) -> str:
        return json.dumps({"query": "q", "query_type": "lexical", "locators": ["xxxxxxxxxxxxxx"]})

    def test_reads_jsonl(self, tmp_path: Path) -> None:
        path = tmp_path / "c.jsonl"
        path.write_text(self._row() + "\n", encoding="utf-8")
        assert len(read_candidates(path)) == 1

    def test_markdown_fences_are_tolerated(self, tmp_path: Path) -> None:
        """A model asked for JSONL often adds them; failing the whole import
        over three backticks helps nobody."""
        path = tmp_path / "c.jsonl"
        path.write_text(f"```jsonl\n{self._row()}\n```\n", encoding="utf-8")
        assert len(read_candidates(path)) == 1

    def test_malformed_json_names_the_line(self, tmp_path: Path) -> None:
        path = tmp_path / "c.jsonl"
        path.write_text("{not json\n", encoding="utf-8")
        with pytest.raises(GoldenSetError, match="line 1"):
            read_candidates(path)

    def test_an_empty_file_is_an_error(self, tmp_path: Path) -> None:
        path = tmp_path / "c.jsonl"
        path.write_text("\n\n", encoding="utf-8")
        with pytest.raises(GoldenSetError, match="no queries"):
            read_candidates(path)

    def test_a_missing_file_is_an_error(self, tmp_path: Path) -> None:
        with pytest.raises(GoldenSetError, match="no candidate file"):
            read_candidates(tmp_path / "absent.jsonl")


class TestSummarise:
    def test_counts(self) -> None:
        resolutions = resolve(
            [
                candidate(),
                candidate(query="bad", locators=["not a real line at all here"]),
                candidate(
                    query="sem",
                    query_type="semantic",
                    locators=["Creeps in this petty pace"],
                ),
            ],
            corpus(),
        )
        assert summarise(resolutions) == {
            "total": 3,
            "accepted": 2,
            "rejected": 1,
            "with_warnings": 0,
            "lexical": 1,
            "semantic": 1,
            "multi_answer": 0,
        }


class TestQuotingConventions:
    """Two things a quoter does that are convention, not error.

    Rejecting either throws away perfectly good queries, and both cost real
    imports before they were handled.
    """

    def _verse(self) -> list[Chunk]:
        # As the corpus holds it: verse, line-broken.
        return [
            make_chunk(
                "verse",
                "MACBETH.\nTomorrow, and tomorrow, and tomorrow,\n"
                "Creeps in this petty pace from day to day.",
                play="THE TRAGEDY OF MACBETH",
            )
        ]

    def test_a_locator_quoted_across_a_line_break_still_matches(self) -> None:
        """Anyone quoting two verse lines joins them with a space.

        Six of the first fifty-one externally-written queries were rejected
        for this before whitespace was collapsed on both sides.
        """
        [resolution] = resolve(
            [
                candidate(
                    locators=["Tomorrow, and tomorrow, and tomorrow, Creeps in this petty pace"]
                )
            ],
            self._verse(),
        )
        assert resolution.ok
        assert resolution.chunk_ids == ["verse"]

    def test_runs_of_whitespace_are_equivalent(self) -> None:
        [resolution] = resolve(
            [candidate(locators=["Creeps    in  this petty pace"])], self._verse()
        )
        assert resolution.ok


class TestTitleComparison:
    """An outside author writes RICHARD III where this corpus says KING RICHARD
    THE THIRD. Warning on that would bury real misattributions in noise."""

    def _plays(self) -> list[Chunk]:
        return [
            make_chunk(
                "r3",
                "KING RICHARD.\nA horse! A horse! My kingdom for a horse!",
                play="KING RICHARD THE THIRD",
            ),
            make_chunk(
                "h5",
                "KING HENRY.\nOnce more unto the breach, dear friends, once more.",
                play="THE LIFE OF KING HENRY THE FIFTH",
            ),
        ]

    def test_a_short_form_title_does_not_warn(self) -> None:
        [resolution] = resolve(
            [candidate(locators=["My kingdom for a horse"], work="RICHARD III")],
            self._plays(),
        )
        assert resolution.ok
        assert resolution.warnings == []

    def test_another_short_form(self) -> None:
        [resolution] = resolve(
            [candidate(locators=["Once more unto the breach"], work="HENRY V")],
            self._plays(),
        )
        assert resolution.warnings == []

    def test_a_genuine_misattribution_still_warns(self) -> None:
        """The case the check exists for: no significant word in common."""
        [resolution] = resolve(
            [candidate(locators=["My kingdom for a horse"], work="KING LEAR")],
            self._plays(),
        )
        assert resolution.ok
        assert "KING LEAR" in resolution.warnings[0]
