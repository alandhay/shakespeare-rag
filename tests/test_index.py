"""Tests for the analysis chain, the chunk record, the BM25 index and indexing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import make_chunk
from scriptrag.config import ChunkingConfig, Config
from scriptrag.index.bm25 import PAYLOAD_VERSION, BM25Index, IndexStaleError
from scriptrag.index.service import IndexService
from scriptrag.index.store import (
    ChunkStore,
    IndexNotBuiltError,
    chunk_from_dict,
    chunk_to_dict,
    fingerprint_chunks,
)
from scriptrag.index.tokenize import normalise, tokenize
from scriptrag.models import Chunk

CHUNKING = ChunkingConfig()


def store_at(directory: Path) -> ChunkStore:
    return ChunkStore(directory, chunks_filename="chunks.jsonl", meta_filename="meta.json")


class TestTokenize:
    def test_lowercases_and_splits(self) -> None:
        assert tokenize("The Quality Of Mercy") == ["the", "quality", "of", "mercy"]

    def test_curly_apostrophes_match_typed_ones(self) -> None:
        """Gutenberg uses U+2019; a user types U+0027. They must agree."""
        assert tokenize("beauty’s rose") == tokenize("beauty's rose")

    def test_intra_word_apostrophes_are_kept(self) -> None:
        assert tokenize("strain’d") == ["strain'd"]

    def test_em_dash_separates_words(self) -> None:
        assert tokenize("mercy—justice") == ["mercy", "justice"]

    def test_ligatures_and_accents_fold(self) -> None:
        assert tokenize("Personæ") == ["personae"]
        assert normalise("naïve") == "naive"

    def test_punctuation_is_dropped(self) -> None:
        assert tokenize("To be, or not to be: that!") == [
            "to",
            "be",
            "or",
            "not",
            "to",
            "be",
            "that",
        ]

    def test_empty_and_symbol_only(self) -> None:
        assert tokenize("") == []
        assert tokenize("   ---  ") == []

    def test_digits_are_kept(self) -> None:
        assert tokenize("ACT 2 SCENE 3") == ["act", "2", "scene", "3"]


class TestChunkRoundTrip:
    def test_survives_serialisation(self) -> None:
        original = make_chunk(
            "c1", "HAMLET.\nWords.", speaker="HAMLET", characters_present=("HAMLET", "HORATIO")
        )
        assert chunk_from_dict(chunk_to_dict(original)) == original

    def test_optional_fields_default(self) -> None:
        minimal = {
            "chunk_id": "c1",
            "doc_id": "d",
            "play": "P",
            "work_kind": "play",
            "kind": "scene",
            "text": "x",
            "char_start": 0,
            "char_end": 1,
        }
        chunk = chunk_from_dict(minimal)
        assert chunk.act is None
        assert chunk.characters_present == ()
        assert chunk.part_count == 1


class TestFingerprint:
    def test_is_stable_for_the_same_input(self) -> None:
        chunks = [make_chunk("a", "one"), make_chunk("b", "two")]
        assert fingerprint_chunks(chunks, CHUNKING) == fingerprint_chunks(chunks, CHUNKING)

    def test_ignores_ordering(self) -> None:
        a, b = make_chunk("a", "one"), make_chunk("b", "two")
        assert fingerprint_chunks([a, b], CHUNKING) == fingerprint_chunks([b, a], CHUNKING)

    def test_changes_when_text_changes(self) -> None:
        """Ids are positional, so text must be hashed or an edit is invisible."""
        before = fingerprint_chunks([make_chunk("a", "one")], CHUNKING)
        after = fingerprint_chunks([make_chunk("a", "ONE")], CHUNKING)
        assert before != after

    def test_changes_when_chunking_config_changes(self) -> None:
        chunks = [make_chunk("a", "one")]
        assert fingerprint_chunks(chunks, CHUNKING) != fingerprint_chunks(
            chunks, ChunkingConfig(max_tokens=123)
        )


class TestChunkStore:
    def test_write_then_read(self, tmp_path: Path) -> None:
        store = store_at(tmp_path)
        chunks = [make_chunk("a", "one"), make_chunk("b", "two")]
        meta = store.write(chunks, chunking=CHUNKING, indexes=["bm25"])

        assert store.exists()
        assert store.read_chunks() == chunks
        assert store.read_meta() == meta
        assert meta.n_chunks == 2
        assert meta.indexes == ["bm25"]

    def test_chunks_file_is_one_json_object_per_line(self, tmp_path: Path) -> None:
        """Plain JSONL so the corpus can be grepped without loading an index."""
        store = store_at(tmp_path)
        store.write([make_chunk("a", "one"), make_chunk("b", "two")], chunking=CHUNKING, indexes=[])
        lines = store.chunks_path.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 2
        assert json.loads(lines[0])["chunk_id"] == "a"

    def test_meta_records_the_chunking_settings(self, tmp_path: Path) -> None:
        store = store_at(tmp_path)
        meta = store.write([make_chunk("a", "one")], chunking=CHUNKING, indexes=[])
        assert meta.chunking["max_tokens"] == CHUNKING.max_tokens

    def test_reading_a_missing_store_raises_a_useful_error(self, tmp_path: Path) -> None:
        store = store_at(tmp_path)
        assert store.exists() is False
        with pytest.raises(IndexNotBuiltError, match="scriptrag index"):
            store.read_chunks()
        with pytest.raises(IndexNotBuiltError, match="scriptrag index"):
            store.read_meta()

    def test_rewrite_replaces_rather_than_appends(self, tmp_path: Path) -> None:
        store = store_at(tmp_path)
        store.write([make_chunk("a", "one"), make_chunk("b", "two")], chunking=CHUNKING, indexes=[])
        store.write([make_chunk("c", "three")], chunking=CHUNKING, indexes=[])
        assert [c.chunk_id for c in store.read_chunks()] == ["c"]


class TestBM25Index:
    def _chunks(self) -> list[Chunk]:
        return [
            make_chunk("mercy", "The quality of mercy is not strained"),
            make_chunk("music", "If music be the food of love play on"),
            make_chunk("horse", "A horse a horse my kingdom for a horse"),
        ]

    def _index(self) -> BM25Index:
        return BM25Index.build(self._chunks(), fingerprint="fp", k1=1.5, b=0.75)

    def test_scores_align_with_chunk_ids(self) -> None:
        index = self._index()
        scores = index.scores("mercy")
        assert len(scores) == len(index.chunk_ids)
        best = index.chunk_ids[max(range(len(scores)), key=scores.__getitem__)]
        assert best == "mercy"

    def test_unmatched_query_scores_zero_everywhere(self) -> None:
        assert all(score == 0.0 for score in self._index().scores("chromodynamics"))

    def test_empty_query_does_not_raise(self) -> None:
        assert self._index().scores("   ") == [0.0, 0.0, 0.0]

    def test_building_over_nothing_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="zero chunks"):
            BM25Index.build([], fingerprint="fp", k1=1.5, b=0.75)

    def test_save_and_load_round_trip(self, tmp_path: Path) -> None:
        path = tmp_path / "bm25.pkl"
        self._index().save(path)
        loaded = BM25Index.load(path, expected_fingerprint="fp")
        assert loaded.chunk_ids == self._index().chunk_ids
        assert loaded.scores("mercy") == self._index().scores("mercy")

    def test_loading_a_missing_index_raises(self, tmp_path: Path) -> None:
        with pytest.raises(IndexNotBuiltError, match="scriptrag index"):
            BM25Index.load(tmp_path / "absent.pkl")

    def test_fingerprint_mismatch_is_refused(self, tmp_path: Path) -> None:
        """Answering from a stale corpus is worse than failing."""
        path = tmp_path / "bm25.pkl"
        self._index().save(path)
        with pytest.raises(IndexStaleError, match="--force"):
            BM25Index.load(path, expected_fingerprint="different")

    def test_stale_payload_version_is_refused(self, tmp_path: Path) -> None:
        import pickle

        path = tmp_path / "bm25.pkl"
        path.write_bytes(pickle.dumps({"payload_version": PAYLOAD_VERSION + 1}))
        with pytest.raises(IndexStaleError, match="rebuild"):
            BM25Index.load(path)

    def test_no_temp_file_is_left_behind(self, tmp_path: Path) -> None:
        self._index().save(tmp_path / "bm25.pkl")
        assert list(tmp_path.glob("*.tmp")) == []


PLAY = """A PLAY
Contents
ACT I
Scene I. A hall
Dramatis Personae
FIRST LORD, a lord

ACT I.
SCENE I. A hall.
Enter First Lord and Second Lord.

FIRST LORD.
The quality of mercy is not strained.

SECOND LORD.
It droppeth as the gentle rain from heaven.

FIRST LORD.
Upon the place beneath.

[Exeunt.]

ACT II.
SCENE I. Another hall.
Enter First Lord.

FIRST LORD.
A horse, a horse, my kingdom for a horse.

SECOND LORD.
None that I would repeat.

FIRST LORD.
Then stay a while.

[Exeunt.]
"""


@pytest.fixture
def indexed(config: Config, corpus_dir: Path, tmp_path: Path) -> Config:
    from conftest import write_script

    write_script(corpus_dir, "play.txt", PLAY)
    config.index.dir = tmp_path / "index"
    return config


class TestIndexService:
    def test_builds_the_chunk_record_and_bm25(self, indexed: Config) -> None:
        result = IndexService(indexed).build()
        assert result.rebuilt is True
        assert result.n_chunks > 0
        assert (indexed.index.dir / indexed.index.chunks_filename).is_file()
        assert (indexed.index.dir / indexed.index.bm25_filename).is_file()

    def test_second_run_is_skipped(self, indexed: Config) -> None:
        """Rebuilding costs a second now and real money once Bedrock is involved."""
        first = IndexService(indexed).build()
        second = IndexService(indexed).build()

        assert second.rebuilt is False
        assert second.skipped_reason is not None
        assert second.fingerprint == first.fingerprint

    def test_force_rebuilds_anyway(self, indexed: Config) -> None:
        IndexService(indexed).build()
        assert IndexService(indexed).build(force=True).rebuilt is True

    def test_a_changed_corpus_triggers_a_rebuild(self, indexed: Config, corpus_dir: Path) -> None:
        from conftest import write_script

        first = IndexService(indexed).build()
        write_script(corpus_dir, "play.txt", PLAY.replace("mercy", "clemency"))
        second = IndexService(indexed).build()

        assert second.rebuilt is True
        assert second.fingerprint != first.fingerprint

    def test_a_missing_bm25_file_triggers_a_rebuild(self, indexed: Config) -> None:
        IndexService(indexed).build()
        (indexed.index.dir / indexed.index.bm25_filename).unlink()
        assert IndexService(indexed).build().rebuilt is True

    def test_unreadable_metadata_triggers_a_rebuild_not_a_crash(self, indexed: Config) -> None:
        IndexService(indexed).build()
        (indexed.index.dir / indexed.index.meta_filename).write_text("{not json", encoding="utf-8")
        assert IndexService(indexed).build().rebuilt is True

    def test_an_empty_corpus_is_an_error(self, config: Config, tmp_path: Path) -> None:
        config.index.dir = tmp_path / "index"
        with pytest.raises(ValueError, match="no chunks"):
            IndexService(config).build()


class TestZeroIdfTerms:
    """`BM25Okapi` uses the classic IDF, log((N-n+0.5)/(n+0.5)).

    That is exactly zero for a term in half the corpus and negative beyond it,
    so a chunk can contain every query word and still score zero. Deciding
    candidacy from the score would silently drop it.
    """

    def _half_corpus(self) -> list[Chunk]:
        return [
            make_chunk("a", "the liege speaks"),
            make_chunk("b", "the liege listens"),
            make_chunk("c", "a horse and a kingdom"),
            make_chunk("d", "a crown and a kingdom"),
        ]

    def test_a_term_in_half_the_corpus_scores_zero(self) -> None:
        index = BM25Index.build(self._half_corpus(), fingerprint="fp", k1=1.5, b=0.75)
        assert all(score == 0.0 for score in index.scores("liege"))

    def test_but_term_overlap_still_identifies_the_right_chunks(self) -> None:
        index = BM25Index.build(self._half_corpus(), fingerprint="fp", k1=1.5, b=0.75)
        matched = [
            cid for cid, hit in zip(index.chunk_ids, index.matches("liege"), strict=True) if hit
        ]
        assert matched == ["a", "b"]

    def test_no_overlap_means_no_match(self) -> None:
        index = BM25Index.build(self._half_corpus(), fingerprint="fp", k1=1.5, b=0.75)
        assert not any(index.matches("chromodynamics"))

    def test_empty_query_matches_nothing(self) -> None:
        index = BM25Index.build(self._half_corpus(), fingerprint="fp", k1=1.5, b=0.75)
        assert not any(index.matches("  "))

    def test_term_sets_survive_a_save_and_load(self, tmp_path: Path) -> None:
        path = tmp_path / "bm25.pkl"
        BM25Index.build(self._half_corpus(), fingerprint="fp", k1=1.5, b=0.75).save(path)
        assert BM25Index.load(path).matches("liege") == [True, True, False, False]
