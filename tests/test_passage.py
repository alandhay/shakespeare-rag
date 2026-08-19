"""Tests for reassembling a chunk into the whole passage a reader wants.

The failure mode here is silent and specific: a wrong span returns a real
scene, correctly typeset and correctly attributed, that simply is not the one
asked for. Nothing raises. So the assertions below are mostly about *which*
passage came back, not whether one did.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime

import pytest

from scriptrag.models import Chunk, RawDocument
from scriptrag.passage import Passage, PassageAssembler, PassageKind, title_case


def expect(passage: Passage | None) -> Passage:
    """Assert a passage came back and narrow the type.

    ``passage_for`` returns ``None`` for an unknown chunk, which these tests
    never pass it. Asserting once here keeps every assertion below about the
    passage rather than about its existence.
    """
    assert passage is not None
    return passage


SCENE_ONE = "SCENE I. A field.\n\nBRUTUS.\nThe game is afoot.\n\nCASSIUS.\nIndeed it is.\n"
SCENE_TWO = "SCENE II. A tent.\n\nBRUTUS.\nGood night, then.\n"
PLAY = SCENE_ONE + "\n" + SCENE_TWO


def document(doc_id: str, text: str, title: str, kind: str = "play") -> RawDocument:
    return RawDocument(
        doc_id=doc_id,
        key=f"{doc_id}.txt",
        uri=f"file://{doc_id}.txt",
        text=text,
        title=title,
        work_kind=kind,
        byte_size=len(text),
        encoding="utf-8",
        text_sha256=hashlib.sha256(text.encode()).hexdigest(),
        fetched_at=datetime.now(UTC),
    )


def chunk(
    chunk_id: str,
    doc_id: str,
    text: str,
    source: str,
    *,
    act: str | None = "ACT I",
    scene: str | None = "SCENE I",
    play: str = "THE TRAGEDY OF JULIUS CAESAR",
    kind: str = "scene",
    work_kind: str = "play",
    characters: tuple[str, ...] = (),
) -> Chunk:
    """A chunk that is a genuine verbatim slice of ``source``.

    Built by locating the text rather than by passing offsets, because the whole
    module depends on that invariant and a fixture that quietly broke it would
    make these tests pass for the wrong reason.
    """
    start = source.index(text)
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        play=play,
        work_kind=work_kind,
        kind=kind,
        text=text,
        char_start=start,
        char_end=start + len(text),
        act=act,
        scene=scene,
        location="Rome",
        characters_present=characters,
        token_estimate=max(1, len(text) // 4),
    )


class TestScenes:
    def _assembler(self) -> PassageAssembler:
        chunks = [
            chunk(
                "c1",
                "d1",
                "SCENE I. A field.\n\nBRUTUS.\nThe game is afoot.",
                PLAY,
                characters=("BRUTUS",),
            ),
            chunk("c2", "d1", "CASSIUS.\nIndeed it is.", PLAY, characters=("CASSIUS",)),
            chunk("c3", "d1", SCENE_TWO.rstrip("\n"), PLAY, scene="SCENE II"),
        ]
        return PassageAssembler(chunks, [document("d1", PLAY, "JULIUS CAESAR")])

    def test_the_parts_of_a_scene_become_one_passage(self) -> None:
        passage = expect(self._assembler().passage_for("c1"))
        assert passage is not None
        assert passage.kind is PassageKind.SCENE
        assert passage.chunk_ids == ("c1", "c2")

    def test_either_part_returns_the_same_passage(self) -> None:
        assembler = self._assembler()
        assert (
            expect(assembler.passage_for("c1")).passage_id
            == expect(assembler.passage_for("c2")).passage_id
        )

    def test_text_between_two_parts_is_restored(self) -> None:
        """The blank line separating the parts belongs to the scene.

        Concatenating chunk texts would lose it. Re-slicing the document cannot.
        """
        passage = expect(self._assembler().passage_for("c1"))
        assert "The game is afoot.\n\nCASSIUS." in passage.text

    def test_a_different_scene_is_a_different_passage(self) -> None:
        assembler = self._assembler()
        assert (
            expect(assembler.passage_for("c3")).passage_id
            != expect(assembler.passage_for("c1")).passage_id
        )

    def test_characters_are_merged_across_parts(self) -> None:
        assert expect(self._assembler().passage_for("c1")).characters == ("BRUTUS", "CASSIUS")

    def test_citation_reads_as_a_person_would_write_it(self) -> None:
        assert expect(self._assembler().passage_for("c1")).citation == (
            "The Tragedy of Julius Caesar, Act I, Scene I"
        )

    def test_neighbours(self) -> None:
        assembler = self._assembler()
        passage = expect(assembler.passage_for("c1"))
        previous, following = assembler.neighbours(passage)
        assert previous is None
        assert following is not None
        assert following.scene == "SCENE II"


SONNETS = (
    "THE SONNETS\n"
    "                    1\n\n" + "From fairest creatures we desire increase,\n" * 8 + "\n"
    "                    2\n\n" + "When forty winters shall besiege thy brow,\n" * 8 + "\n"
    "                    3\n\n" + "Look in thy glass and tell the face thou viewest,\n" * 8
)


class TestNumberedSections:
    """One chunk covers several sonnets, so the chunk alone cannot identify one."""

    def _assembler(self) -> PassageAssembler:
        # A single chunk spanning all three sonnets, as the real chunker produces.
        whole = chunk(
            "s1",
            "d2",
            SONNETS.strip(),
            SONNETS,
            act=None,
            scene=None,
            play="THE SONNETS",
            kind="poem_part",
            work_kind="poem",
        )
        return PassageAssembler([whole], [document("d2", SONNETS, "THE SONNETS", "poem")])

    def test_a_sonnet_is_its_own_passage(self) -> None:
        passage = expect(self._assembler().passage_for("s1", query="When forty winters besiege"))
        assert passage.kind is PassageKind.SONNET
        assert passage.label == "2"
        assert "When forty winters" in passage.text
        assert "Look in thy glass" not in passage.text

    def test_the_query_decides_which_one(self) -> None:
        assembler = self._assembler()
        first = expect(
            assembler.passage_for("s1", query="From fairest creatures we desire increase")
        )
        third = expect(assembler.passage_for("s1", query="Look in thy glass and tell the face"))
        assert first.label == "1"
        assert third.label == "3"

    def test_without_a_query_it_falls_back_to_the_opening_section(self) -> None:
        """Deterministic rather than arbitrary: silence must not pick at random."""
        assert expect(self._assembler().passage_for("s1")).label == "1"

    def test_the_citation_names_the_sonnet(self) -> None:
        passage = expect(self._assembler().passage_for("s1", query="When forty winters"))
        assert passage.citation == "The Sonnets, Sonnet 2"

    def test_a_query_matching_nothing_still_answers(self) -> None:
        assert self._assembler().passage_for("s1", query="zzzz qqqq") is not None


SHORT_POEM = "THE PHOENIX AND THE TURTLE\n\n" + "Let the bird of loudest lay,\n" * 30
LONG_POEM = "VENUS AND ADONIS\n\n" + "Even as the sun with purple-coloured face,\n" * 900


class TestPoems:
    def test_a_short_poem_is_returned_whole_and_complete(self) -> None:
        piece = chunk(
            "p1",
            "d3",
            SHORT_POEM.strip(),
            SHORT_POEM,
            act=None,
            scene=None,
            play="THE PHOENIX AND THE TURTLE",
            kind="poem_part",
            work_kind="poem",
        )
        assembler = PassageAssembler(
            [piece], [document("d3", SHORT_POEM, "THE PHOENIX AND THE TURTLE", "poem")]
        )
        passage = expect(assembler.passage_for("p1"))
        assert passage.kind is PassageKind.POEM
        assert passage.complete is True

    def test_a_long_poem_is_an_excerpt_and_says_so(self) -> None:
        """There is no honest whole smaller than the work, so it is not claimed."""
        head = LONG_POEM[:3000]
        piece = chunk(
            "p2",
            "d4",
            head,
            LONG_POEM,
            act=None,
            scene=None,
            play="VENUS AND ADONIS",
            kind="poem_part",
            work_kind="poem",
        )
        assembler = PassageAssembler(
            [piece], [document("d4", LONG_POEM, "VENUS AND ADONIS", "poem")]
        )
        passage = expect(assembler.passage_for("p2"))
        assert passage.kind is PassageKind.EXCERPT
        assert passage.complete is False


class TestDegradedInput:
    def test_an_unknown_chunk_returns_none(self) -> None:
        assembler = PassageAssembler([], [])
        assert assembler.passage_for("nope") is None

    def test_a_chunk_whose_document_is_missing_falls_back_to_its_own_text(self) -> None:
        """Answerable-but-narrower beats failing the request outright."""
        orphan = chunk("o1", "gone", "BRUTUS.\nThe game is afoot.", PLAY)
        assembler = PassageAssembler([orphan], [])
        passage = expect(assembler.passage_for("o1"))
        assert passage is not None
        assert passage.text == "BRUTUS.\nThe game is afoot."
        assert passage.complete is False


@pytest.mark.parametrize(
    ("shouted", "expected"),
    [
        ("THE MERCHANT OF VENICE", "The Merchant of Venice"),
        ("ACT IV", "Act IV"),
        ("SCENE II", "Scene II"),
        ("THE WINTER’S TALE", "The Winter’s Tale"),
        # Already typeset properly: leave it alone rather than re-casing it.
        ("A Midsummer Night's Dream", "A Midsummer Night's Dream"),
    ],
)
def test_title_case(shouted: str, expected: str) -> None:
    assert title_case(shouted) == expected
