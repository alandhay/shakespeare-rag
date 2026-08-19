"""Tests for the structural parser.

The fixtures in ``tests/fixtures/`` are small but deliberately reproduce the
awkward shapes found in the real corpus: a contents block whose entries look
like scene headings, a cast list containing cue-shaped lines, a chorus sitting
between an act heading and its first scene, and a prologue *inside* an act.
"""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import pytest

from scriptrag.chunk.parser import (
    ParsedWork,
    _normalise_speaker,
    _split_turns,
    characters_in,
    find_body,
    parse_work,
)
from scriptrag.ingest.works import WorkKind

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def tiny() -> str:
    return (FIXTURES / "tiny_play.txt").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def chorus() -> str:
    return (FIXTURES / "play_with_chorus.txt").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def parsed_tiny(tiny: str) -> ParsedWork:
    return parse_work(tiny, title="THE TRAGEDY OF THE TEST", kind=WorkKind.PLAY)


@pytest.fixture(scope="module")
def parsed_chorus(chorus: str) -> ParsedWork:
    return parse_work(chorus, title="THE PLAY WITH A CHORUS", kind=WorkKind.PLAY)


class TestNormaliseSpeaker:
    def test_accepts_ordinary_names(self) -> None:
        assert _normalise_speaker("HAMLET") == "HAMLET"
        assert _normalise_speaker("FIRST LORD") == "FIRST LORD"

    def test_strips_trailing_punctuation(self) -> None:
        assert _normalise_speaker("HAMLET,") == "HAMLET"

    def test_rejects_structural_headings(self) -> None:
        assert _normalise_speaker("ACT I") is None
        assert _normalise_speaker("SCENE II") is None
        assert _normalise_speaker("PROLOGUE") is None

    def test_rejects_nonsense(self) -> None:
        assert _normalise_speaker("") is None
        assert _normalise_speaker("   ") is None
        assert _normalise_speaker("---") is None
        assert _normalise_speaker("X" * 80) is None


class TestFindBody:
    def test_skips_contents_block_and_cast_list(self, tiny: str) -> None:
        found = find_body(tiny)
        assert found is not None
        start, end = found
        body = tiny[start:end]
        assert body.startswith("ACT I\nSCENE I. A hall.")
        assert "Dramatis Personae" not in body
        assert "ALPHA, a lord" not in body

    def test_body_runs_to_the_end_of_the_work(self, tiny: str) -> None:
        found = find_body(tiny)
        assert found is not None
        assert found[1] == len(tiny)

    def test_contents_entries_are_not_mistaken_for_scenes(self, tiny: str) -> None:
        """A contents entry is followed by another heading, not by dialogue.

        Every mixed-case ``Scene N.`` line belongs to the contents block, so
        none of them may survive into the body.
        """
        found = find_body(tiny)
        assert found is not None
        body = tiny[found[0] : found[1]]
        assert "Scene I." not in body
        assert "Scene II." not in body

    def test_poem_like_text_has_no_body(self) -> None:
        assert find_body("VENUS AND ADONIS\n\nEven as the sun with purple-colour'd face\n") is None

    def test_empty_text(self) -> None:
        assert find_body("") is None


class TestParseStructure:
    def test_finds_every_scene(self, parsed_tiny: ParsedWork) -> None:
        assert parsed_tiny.ok
        assert [s.scene for s in parsed_tiny.scenes] == ["SCENE I", "SCENE II", "SCENE I"]

    def test_scenes_carry_their_act(self, parsed_tiny: ParsedWork) -> None:
        assert [s.act for s in parsed_tiny.scenes] == ["ACT I", "ACT I", "ACT II"]

    def test_locations_are_captured(self, parsed_tiny: ParsedWork) -> None:
        assert [s.location for s in parsed_tiny.scenes] == ["A hall", "A garden", "The same"]

    def test_speakers_are_collected(self, parsed_tiny: ParsedWork) -> None:
        assert parsed_tiny.speakers == {"ALPHA", "BETA", "GAMMA"}

    def test_cast_list_entries_are_not_speakers(self, parsed_tiny: ParsedWork) -> None:
        """`ALPHA, a lord` is a cast entry, not a cue -- it has lowercase."""
        assert all("," not in speaker for speaker in parsed_tiny.speakers)

    def test_speech_count(self, parsed_tiny: ParsedWork) -> None:
        assert parsed_tiny.n_speeches == 6

    def test_acts_are_listed_in_order(self, parsed_tiny: ParsedWork) -> None:
        assert parsed_tiny.acts == ("ACT I", "ACT II")


class TestTurns:
    def test_turns_tile_their_scene_exactly(self, tiny: str, parsed_tiny: ParsedWork) -> None:
        """No gaps and no overlaps, so any run of turns is a verbatim slice."""
        for scene in parsed_tiny.scenes:
            assert scene.turns[0].char_start == scene.char_start
            assert scene.turns[-1].char_end == scene.char_end
            for earlier, later in pairwise(scene.turns):
                assert earlier.char_end == later.char_start

    def test_opening_stage_direction_has_no_speaker(self, parsed_tiny: ParsedWork) -> None:
        first = parsed_tiny.scenes[0].turns[0]
        assert first.speaker is None
        assert first.is_speech is False

    def test_each_speech_starts_at_its_cue(self, tiny: str, parsed_tiny: ParsedWork) -> None:
        for scene in parsed_tiny.scenes:
            for turn in scene.turns:
                if turn.is_speech:
                    assert tiny[turn.char_start :].startswith(f"{turn.speaker}.")

    def test_stage_direction_is_not_a_speaker(self, parsed_tiny: ParsedWork) -> None:
        speakers = {t.speaker for s in parsed_tiny.scenes for t in s.turns}
        assert "Enter Alpha and Beta" not in speakers
        assert not any(s and s.startswith("[") for s in speakers)

    def test_inline_cue_is_detected(self) -> None:
        """`FIRST GAOLER. You shall not...` -- cue and speech on one line."""
        text = "SCENE I. A cell.\nFIRST GAOLER. You shall not now be stolen.\n"
        turns = _split_turns(text, 0, len(text))
        assert [t.speaker for t in turns] == [None, "FIRST GAOLER"]

    def test_scene_with_no_cues_yields_one_unattributed_turn(self) -> None:
        text = "SCENE I. A field.\nEnter all. They fight.\n"
        turns = _split_turns(text, 0, len(text))
        assert len(turns) == 1
        assert turns[0].speaker is None

    def test_empty_span_yields_no_turns(self) -> None:
        assert _split_turns("   \n  ", 0, 6) == ()


class TestChorusAndInterludes:
    def test_chorus_between_act_and_scene_is_not_dropped(
        self, parsed_chorus: ParsedWork, chorus: str
    ) -> None:
        """Content under a bare act heading is a section in its own right.

        This is the *Pericles* shape; missing it silently lost every Gower
        chorus from the corpus.
        """
        gower = [s for s in parsed_chorus.scenes if s.scene is None]
        assert gower, "the chorus section was dropped"
        assert "ancient Gower is come" in chorus[gower[0].char_start : gower[0].char_end]

    def test_chorus_section_belongs_to_its_act(self, parsed_chorus: ParsedWork) -> None:
        gower = next(s for s in parsed_chorus.scenes if s.scene is None)
        assert gower.act == "ACT I"

    def test_prologue_is_kept_as_its_own_section(self, parsed_chorus: ParsedWork) -> None:
        """The *A Midsummer Night's Dream* shape: a prologue inside an act."""
        assert any(s.scene == "PROLOGUE" for s in parsed_chorus.scenes)

    def test_prologue_does_not_relabel_the_act(self, parsed_chorus: ParsedWork) -> None:
        prologue = next(s for s in parsed_chorus.scenes if s.scene == "PROLOGUE")
        assert prologue.act == "ACT II"

    def test_bare_act_heading_with_no_content_makes_no_section(
        self, parsed_tiny: ParsedWork
    ) -> None:
        """`ACT I` directly above `SCENE I` must not become a chunk saying "ACT I"."""
        assert all(s.scene is not None for s in parsed_tiny.scenes)

    def test_sections_are_in_document_order(self, parsed_chorus: ParsedWork) -> None:
        starts = [s.char_start for s in parsed_chorus.scenes]
        assert starts == sorted(starts)


class TestParseFailure:
    def test_poem_parses_successfully_with_no_structure(self) -> None:
        """A poem has no acts or speakers; claiming otherwise would be a lie."""
        result = parse_work("Some verse\n", title="A POEM", kind=WorkKind.POEM)
        assert result.ok
        assert result.scenes == ()
        assert result.speakers == frozenset()

    def test_unparseable_play_fails_loudly(self) -> None:
        result = parse_work("Just prose, no structure at all.\n", title="X", kind=WorkKind.PLAY)
        assert not result.ok
        assert result.failure is not None
        assert "no scene" in result.failure

    def test_failure_yields_no_scenes(self) -> None:
        result = parse_work("nothing here", title="X", kind=WorkKind.PLAY)
        assert result.scenes == ()


class TestCharactersIn:
    def test_credits_a_character_named_in_an_entrance(self, tiny: str) -> None:
        known = frozenset({"ALPHA", "BETA", "GAMMA"})
        present = characters_in(tiny, (0, len(tiny)), known)
        assert set(present) == {"ALPHA", "BETA", "GAMMA"}

    def test_only_known_speakers_can_be_credited(self, tiny: str) -> None:
        """Prose must never be able to invent a character."""
        assert characters_in(tiny, (0, len(tiny)), frozenset({"ZETA"})) == ()

    def test_empty_span(self) -> None:
        assert characters_in("", (0, 0), frozenset({"ALPHA"})) == ()
