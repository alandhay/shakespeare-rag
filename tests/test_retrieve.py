"""Tests for the retrieval interface, metadata filters and BM25 retrieval."""

from __future__ import annotations

from itertools import pairwise

import pytest

from conftest import make_chunk
from scriptrag.index.bm25 import BM25Index
from scriptrag.models import Chunk
from scriptrag.retrieve import BM25Retriever, ChunkFilter, FilterError, Result, Retriever

HAMLET = "THE TRAGEDY OF HAMLET, PRINCE OF DENMARK"
MERCHANT = "THE MERCHANT OF VENICE"


def corpus() -> list[Chunk]:
    return [
        make_chunk(
            "mercy",
            "PORTIA.\nThe quality of mercy is not strained, it droppeth as the gentle rain.",
            play=MERCHANT,
            act="ACT IV",
            scene="SCENE I",
            speaker="PORTIA",
            characters_present=("PORTIA", "SHYLOCK"),
        ),
        make_chunk(
            "soliloquy",
            "HAMLET.\nTo be, or not to be, that is the question.",
            play=HAMLET,
            act="ACT III",
            scene="SCENE I",
            speaker="HAMLET",
            characters_present=("HAMLET", "OPHELIA"),
        ),
        make_chunk(
            "ghost",
            "HORATIO.\nLook, my lord, it comes. The ghost walks the battlements.",
            play=HAMLET,
            act="ACT I",
            scene="SCENE I",
            characters_present=("HORATIO", "BARNARDO", "KING HENRY"),
        ),
        make_chunk(
            "sonnet",
            "Shall I compare thee to a summer's day? Thou art more lovely.",
            play="THE SONNETS",
            act=None,
            scene=None,
            work_kind="poem",
            kind="poem_part",
        ),
    ]


def retriever(chunks: list[Chunk] | None = None) -> BM25Retriever:
    chunks = chunks or corpus()
    index = BM25Index.build(chunks, fingerprint="fp", k1=1.5, b=0.75)
    return BM25Retriever(index, chunks)


class TestProtocol:
    def test_bm25_satisfies_the_retriever_protocol(self) -> None:
        """All four configurations must be interchangeable to be comparable."""
        assert isinstance(retriever(), Retriever)

    def test_results_carry_provenance(self) -> None:
        result = retriever().search("mercy", k=1)[0]
        assert isinstance(result, Result)
        assert result.retriever == "bm25"
        assert result.rank == 1
        assert result.chunk_id == "mercy"


class TestChunkFilterParsing:
    def test_empty_filter(self) -> None:
        assert ChunkFilter.from_dict(None).is_empty
        assert ChunkFilter.from_dict({}).is_empty

    def test_unknown_key_is_rejected(self) -> None:
        """A silently-ignored typo would invalidate an evaluation run."""
        with pytest.raises(FilterError, match="unknown filter key"):
            ChunkFilter.from_dict({"plays": "Hamlet"})

    def test_empty_value_is_rejected(self) -> None:
        with pytest.raises(FilterError, match="empty value"):
            ChunkFilter.from_dict({"play": "   "})

    def test_a_single_character_may_be_given_as_a_string(self) -> None:
        assert ChunkFilter.from_dict({"characters_present": "Ophelia"}).characters_present == (
            "Ophelia",
        )

    def test_describe_is_readable(self) -> None:
        described = ChunkFilter.from_dict(
            {"play": "Hamlet", "characters_present": ["Hamlet", "Ophelia"]}
        ).describe()
        assert "play=Hamlet" in described
        assert "Hamlet+Ophelia" in described


class TestChunkFilterMatching:
    def _chunks(self) -> dict[str, Chunk]:
        return {c.chunk_id: c for c in corpus()}

    def test_play_matches_on_substring(self) -> None:
        """`play="Hamlet"` must match `THE TRAGEDY OF HAMLET, PRINCE OF DENMARK`."""
        assert ChunkFilter.from_dict({"play": "Hamlet"}).matches(self._chunks()["soliloquy"])
        assert not ChunkFilter.from_dict({"play": "Hamlet"}).matches(self._chunks()["mercy"])

    def test_play_is_case_insensitive(self) -> None:
        assert ChunkFilter.from_dict({"play": "hAmLeT"}).matches(self._chunks()["soliloquy"])

    def test_act_accepts_bare_or_prefixed(self) -> None:
        for value in ("ACT IV", "act iv", "IV"):
            assert ChunkFilter.from_dict({"act": value}).matches(self._chunks()["mercy"])

    def test_act_does_not_match_a_different_act(self) -> None:
        assert not ChunkFilter.from_dict({"act": "I"}).matches(self._chunks()["mercy"])

    def test_act_filter_excludes_chunks_with_no_act(self) -> None:
        assert not ChunkFilter.from_dict({"act": "I"}).matches(self._chunks()["sonnet"])

    def test_scene_accepts_bare_or_prefixed(self) -> None:
        assert ChunkFilter.from_dict({"scene": "SCENE I"}).matches(self._chunks()["ghost"])
        assert ChunkFilter.from_dict({"scene": "I"}).matches(self._chunks()["ghost"])

    def test_speaker_matches_whole_name(self) -> None:
        assert ChunkFilter.from_dict({"speaker": "portia"}).matches(self._chunks()["mercy"])

    def test_speaker_filter_excludes_multi_speaker_chunks(self) -> None:
        assert not ChunkFilter.from_dict({"speaker": "HORATIO"}).matches(self._chunks()["ghost"])

    def test_character_matches_a_whole_word_of_a_compound_name(self) -> None:
        """`Henry` should find `KING HENRY`."""
        assert ChunkFilter.from_dict({"characters_present": "Henry"}).matches(
            self._chunks()["ghost"]
        )

    def test_character_does_not_match_a_bare_substring(self) -> None:
        """`OR` must not match `HORATIO`."""
        assert not ChunkFilter.from_dict({"characters_present": "OR"}).matches(
            self._chunks()["ghost"]
        )

    def test_multiple_characters_must_all_be_present(self) -> None:
        both = ChunkFilter.from_dict({"characters_present": ["HAMLET", "OPHELIA"]})
        assert both.matches(self._chunks()["soliloquy"])

        impossible = ChunkFilter.from_dict({"characters_present": ["HAMLET", "PORTIA"]})
        assert not impossible.matches(self._chunks()["soliloquy"])

    def test_work_kind_and_kind(self) -> None:
        assert ChunkFilter.from_dict({"work_kind": "poem"}).matches(self._chunks()["sonnet"])
        assert not ChunkFilter.from_dict({"work_kind": "play"}).matches(self._chunks()["sonnet"])
        assert ChunkFilter.from_dict({"kind": "poem_part"}).matches(self._chunks()["sonnet"])

    def test_clauses_combine_with_and(self) -> None:
        assert ChunkFilter.from_dict({"play": "Hamlet", "act": "III"}).matches(
            self._chunks()["soliloquy"]
        )
        assert not ChunkFilter.from_dict({"play": "Hamlet", "act": "IV"}).matches(
            self._chunks()["soliloquy"]
        )


class TestBM25Search:
    def test_finds_the_right_chunk(self) -> None:
        assert retriever().search("quality of mercy", k=3)[0].chunk_id == "mercy"

    def test_ranks_are_sequential_from_one(self) -> None:
        results = retriever().search("the", k=4)
        assert [r.rank for r in results] == list(range(1, len(results) + 1))

    def test_scores_are_non_increasing(self) -> None:
        results = retriever().search("the", k=4)
        assert all(a.score >= b.score for a, b in pairwise(results))

    def test_k_is_respected(self) -> None:
        assert len(retriever().search("the", k=2)) == 2

    def test_only_chunks_sharing_a_term_are_returned(self) -> None:
        """Padding to k would make "found nothing" look like "found something"."""
        results = retriever().search("mercy", k=10)
        assert [r.chunk_id for r in results] == ["mercy"]

    def test_a_chunk_scoring_zero_is_still_returned_when_it_matches(self) -> None:
        """A term in half the corpus has zero IDF; the chunk still contains it."""
        chunks = [
            make_chunk("a", "the liege speaks"),
            make_chunk("b", "the liege listens"),
            make_chunk("c", "a horse and a kingdom"),
            make_chunk("d", "a crown and a kingdom"),
        ]
        results = retriever(chunks).search("liege", k=10)
        assert {r.chunk_id for r in results} == {"a", "b"}
        assert all(r.score == 0.0 for r in results)

    def test_a_query_matching_nothing_returns_nothing(self) -> None:
        assert retriever().search("chromodynamics", k=10) == []

    def test_an_empty_query_returns_nothing(self) -> None:
        assert retriever().search("   ", k=10) == []

    def test_results_are_deterministic_across_calls(self) -> None:
        """Ties are common; the eval must be repeatable."""
        engine = retriever()
        first = [r.chunk_id for r in engine.search("the", k=4)]
        second = [r.chunk_id for r in engine.search("the", k=4)]
        assert first == second

    def test_typographic_and_typed_apostrophes_agree(self) -> None:
        """The corpus sets apostrophes as U+2019; a user types U+0027.

        A corpus of several chunks is needed here, not one: BM25 gives a term
        appearing in every document an IDF of zero, so a single-chunk index
        scores everything zero regardless of how it tokenised.
        """
        engine = retriever()
        typed = engine.search("summer's day", k=3)
        typographic = engine.search("summer’s day", k=3)

        assert typed, "expected the sonnet chunk to match"
        assert [r.chunk_id for r in typed] == [r.chunk_id for r in typographic]
        assert typed[0].chunk_id == "sonnet"


class TestBM25SearchWithFilters:
    def test_filter_narrows_results(self) -> None:
        results = retriever().search("the", k=10, filters={"play": "Hamlet"})
        assert results
        assert all(r.chunk.play == HAMLET for r in results)

    def test_filter_can_exclude_everything(self) -> None:
        assert retriever().search("mercy", k=10, filters={"play": "Macbeth"}) == []

    def test_character_filter(self) -> None:
        results = retriever().search("the", k=10, filters={"characters_present": "Ophelia"})
        assert [r.chunk_id for r in results] == ["soliloquy"]

    def test_ranks_are_renumbered_after_filtering(self) -> None:
        """A filtered result list must read 1..n, not carry global positions."""
        results = retriever().search("the", k=10, filters={"play": "Hamlet"})
        assert [r.rank for r in results] == list(range(1, len(results) + 1))

    def test_filtering_does_not_change_scores(self) -> None:
        """IDF stays a property of the corpus, not of the user's filter."""
        engine = retriever()
        unfiltered = {r.chunk_id: r.score for r in engine.search("the", k=10)}
        filtered = engine.search("the", k=10, filters={"play": "Hamlet"})
        for result in filtered:
            assert result.score == pytest.approx(unfiltered[result.chunk_id])

    def test_unknown_filter_key_raises(self) -> None:
        with pytest.raises(FilterError):
            retriever().search("mercy", k=1, filters={"nonsense": "x"})


class TestConstructionSafety:
    def test_index_and_chunks_must_agree(self) -> None:
        """A row-order mismatch would attribute every score to the wrong chunk."""
        chunks = corpus()
        index = BM25Index.build(chunks, fingerprint="fp", k1=1.5, b=0.75)
        with pytest.raises(ValueError, match="absent from the chunk record"):
            BM25Retriever(index, chunks[:2])

    def test_chunks_are_reordered_to_match_the_index(self) -> None:
        chunks = corpus()
        index = BM25Index.build(chunks, fingerprint="fp", k1=1.5, b=0.75)
        engine = BM25Retriever(index, list(reversed(chunks)))
        assert engine.search("quality of mercy", k=1)[0].chunk_id == "mercy"
