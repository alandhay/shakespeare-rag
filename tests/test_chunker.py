"""Tests for chunking: budgets, split points, metadata and invariants."""

from __future__ import annotations

from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path

import pytest

from scriptrag.chunk.chunker import Chunker, estimate_tokens
from scriptrag.config import ChunkingConfig
from scriptrag.models import ChunkKind, ChunkReport, RawDocument

FIXTURES = Path(__file__).parent / "fixtures"


def document(
    text: str, *, title: str = "THE TRAGEDY OF THE TEST", kind: str = "play"
) -> RawDocument:
    return RawDocument(
        doc_id="test-doc",
        key="test.txt",
        uri="file:///test.txt",
        text=text,
        title=title,
        work_kind=kind,
        text_sha256="0" * 64,
        byte_size=len(text),
        encoding="utf-8",
        fetched_at=datetime.now(UTC),
    )


@pytest.fixture(scope="module")
def tiny_text() -> str:
    return (FIXTURES / "tiny_play.txt").read_text(encoding="utf-8")


def chunk_all(
    text: str, config: ChunkingConfig, **kwargs: str
) -> tuple[RawDocument, ChunkReport]:
    doc = document(text, **kwargs)
    report = Chunker(config).run([doc])
    return doc, report


class TestEstimateTokens:
    def test_scales_with_length(self) -> None:
        assert estimate_tokens("a" * 400, 4.0) == 100

    def test_rounds_up(self) -> None:
        assert estimate_tokens("abcde", 4.0) == 2

    def test_empty(self) -> None:
        assert estimate_tokens("", 4.0) == 0


class TestSceneLevelChunking:
    def test_a_scene_that_fits_becomes_one_chunk(self, tiny_text: str) -> None:
        _, report = chunk_all(tiny_text, ChunkingConfig(max_tokens=10_000))
        assert report.n_chunks == 3  # three scenes
        assert all(c.kind == ChunkKind.SCENE for c in report.chunks)
        assert all(c.part_count == 1 for c in report.chunks)

    def test_metadata_is_attached(self, tiny_text: str) -> None:
        _, report = chunk_all(tiny_text, ChunkingConfig(max_tokens=10_000))
        first = report.chunks[0]
        assert first.play == "THE TRAGEDY OF THE TEST"
        assert first.act == "ACT I"
        assert first.scene == "SCENE I"
        assert first.location == "A hall"
        assert first.work_kind == "play"

    def test_characters_present_covers_speakers_and_entrances(self, tiny_text: str) -> None:
        _, report = chunk_all(tiny_text, ChunkingConfig(max_tokens=10_000))
        assert set(report.chunks[0].characters_present) == {"ALPHA", "BETA"}

    def test_a_whole_scene_chunk_has_no_single_speaker(self, tiny_text: str) -> None:
        _, report = chunk_all(tiny_text, ChunkingConfig(max_tokens=10_000))
        assert all(c.speaker is None for c in report.chunks)

    def test_chunk_ids_are_unique_and_readable(self, tiny_text: str) -> None:
        _, report = chunk_all(tiny_text, ChunkingConfig(max_tokens=10_000))
        ids = [c.chunk_id for c in report.chunks]
        assert len(ids) == len(set(ids))
        assert ids[0].startswith("the-tragedy-of-the-test-s0000-p00")

    def test_chunk_ids_are_stable_across_runs(self, tiny_text: str) -> None:
        """Ids go into the golden set by hand; they must not move."""
        _, first = chunk_all(tiny_text, ChunkingConfig(max_tokens=10_000))
        _, second = chunk_all(tiny_text, ChunkingConfig(max_tokens=10_000))
        assert [c.chunk_id for c in first.chunks] == [c.chunk_id for c in second.chunks]


class TestSplittingLongScenes:
    def _config(self) -> ChunkingConfig:
        # Small enough that every fixture scene must be split.
        return ChunkingConfig(max_tokens=12, min_tokens=1, chars_per_token=4.0)

    def test_long_scene_is_split(self, tiny_text: str) -> None:
        _, report = chunk_all(tiny_text, self._config())
        assert any(c.part_count > 1 for c in report.chunks)
        assert any(c.kind == ChunkKind.SCENE_PART for c in report.chunks)

    def test_parts_are_numbered_and_counted(self, tiny_text: str) -> None:
        _, report = chunk_all(tiny_text, self._config())
        by_scene: dict[tuple[str | None, str | None], list[int]] = {}
        for chunk in report.chunks:
            by_scene.setdefault((chunk.act, chunk.scene), []).append(chunk.part_index)
        for parts in by_scene.values():
            assert parts == list(range(len(parts)))

    def test_no_chunk_begins_mid_speech(self, tiny_text: str) -> None:
        """The rule the brief is most explicit about."""
        _, report = chunk_all(tiny_text, self._config())
        for chunk in report.chunks:
            if chunk.part_index == 0:
                continue
            first_line = chunk.text.lstrip().split("\n", 1)[0]
            assert first_line.endswith(".") or first_line.startswith(("[", "Enter", "Exit"))

    def test_parts_are_contiguous_and_disjoint(self, tiny_text: str) -> None:
        _, report = chunk_all(tiny_text, self._config())
        ordered = sorted(report.chunks, key=lambda c: c.char_start)
        for earlier, later in pairwise(ordered):
            assert earlier.char_end <= later.char_start

    def test_a_single_speech_chunk_carries_its_speaker(self, tiny_text: str) -> None:
        _, report = chunk_all(tiny_text, self._config())
        solo = [c for c in report.chunks if c.speaker is not None]
        assert solo, "expected at least one single-speech chunk"
        for chunk in solo:
            assert chunk.text.lstrip().startswith(f"{chunk.speaker}.")

    def test_an_oversized_speech_is_kept_whole(self) -> None:
        """Cutting mid-speech is forbidden, so the budget yields instead."""
        long_speech = "\n".join(f"Line {i} of a very long oration." for i in range(200))
        text = (
            "THE LONG ONE\nContents\nACT I\nScene I. Here\nDramatis Personae\nALPHA, a lord\n\n"
            "ACT I\nSCENE I. Here.\nEnter Alpha.\n\n"
            f"ALPHA.\n{long_speech}\n\nBETA.\nBrief.\n\nGAMMA.\nAlso brief.\n"
        )
        _, report = chunk_all(text, ChunkingConfig(max_tokens=50, min_tokens=1))
        oversized = [c for c in report.chunks if c.kind == ChunkKind.OVERSIZED_SPEECH]
        assert oversized
        assert oversized[0].token_estimate > 50
        assert "Line 199" in oversized[0].text

    def test_runt_tail_is_merged_back(self, tiny_text: str) -> None:
        """A two-line trailing fragment is useless to retrieve on its own.

        Only the tail can be short -- interior groups are filled to the budget
        -- so the fold happens once per scene, removing exactly one part.
        """
        def part_counts(min_tokens: int) -> dict[tuple[str | None, str | None], int]:
            config = ChunkingConfig(max_tokens=12, min_tokens=min_tokens, chars_per_token=4.0)
            _, report = chunk_all(tiny_text, config)
            counts: dict[tuple[str | None, str | None], int] = {}
            for chunk in report.chunks:
                counts[(chunk.act, chunk.scene)] = counts.get((chunk.act, chunk.scene), 0) + 1
            return counts

        without = part_counts(1)
        with_merge = part_counts(1000)

        assert with_merge.keys() == without.keys()
        assert sum(with_merge.values()) < sum(without.values())
        for key, count in with_merge.items():
            assert count == max(1, without[key] - 1)


class TestInvariants:
    @pytest.mark.parametrize("max_tokens", [12, 60, 400, 10_000])
    def test_every_chunk_is_a_verbatim_slice(self, tiny_text: str, max_tokens: int) -> None:
        """The invariant that makes char offsets trustworthy for citation."""
        doc, report = chunk_all(tiny_text, ChunkingConfig(max_tokens=max_tokens, min_tokens=1))
        for chunk in report.chunks:
            assert doc.text[chunk.char_start : chunk.char_end] == chunk.text

    @pytest.mark.parametrize("max_tokens", [12, 60, 400, 10_000])
    def test_no_chunk_is_empty(self, tiny_text: str, max_tokens: int) -> None:
        _, report = chunk_all(tiny_text, ChunkingConfig(max_tokens=max_tokens, min_tokens=1))
        assert all(chunk.text.strip() for chunk in report.chunks)

    def test_front_matter_never_becomes_a_chunk(self, tiny_text: str) -> None:
        _, report = chunk_all(tiny_text, ChunkingConfig(max_tokens=10_000))
        joined = "\n".join(c.text for c in report.chunks)
        assert "Dramatis Personae" not in joined
        assert "ALPHA, a lord" not in joined


class TestPoems:
    def test_poem_is_chunked_without_dramatic_metadata(self) -> None:
        poem = "\n\n".join(f"Stanza {i} line one.\nStanza {i} line two." for i in range(20))
        _, report = chunk_all(poem, ChunkingConfig(max_tokens=20), title="A POEM", kind="poem")

        assert report.n_chunks > 1
        for chunk in report.chunks:
            assert chunk.kind == ChunkKind.POEM_PART
            assert chunk.act is None
            assert chunk.scene is None
            assert chunk.speaker is None
            assert chunk.characters_present == ()

    def test_poem_chunks_are_verbatim_slices(self) -> None:
        poem = "\n\n".join(f"Stanza {i}." for i in range(30))
        doc, report = chunk_all(poem, ChunkingConfig(max_tokens=10), title="A POEM", kind="poem")
        for chunk in report.chunks:
            assert doc.text[chunk.char_start : chunk.char_end] == chunk.text

    def test_a_short_poem_is_one_chunk(self) -> None:
        _, report = chunk_all("A tiny verse.\n", ChunkingConfig(), title="P", kind="poem")
        assert report.n_chunks == 1


class TestReporting:
    def test_parse_failure_is_recorded_not_raised(self) -> None:
        _, report = chunk_all("prose with no structure", ChunkingConfig())
        assert report.n_chunks == 0
        assert len(report.failed) == 1
        assert report.failed[0].failure is not None
        assert report.parse_coverage() == 0.0

    def test_successful_work_records_statistics(self, tiny_text: str) -> None:
        _, report = chunk_all(tiny_text, ChunkingConfig(max_tokens=10_000))
        result = report.parsed[0]
        assert result.n_acts == 2
        assert result.n_scenes == 3
        assert result.n_speeches == 6
        assert result.n_speakers == 3
        assert result.n_chunks == 3

    def test_coverage_excludes_front_matter_only(self, tiny_text: str) -> None:
        _, report = chunk_all(tiny_text, ChunkingConfig(max_tokens=10_000))
        assert 0.5 < report.parsed[0].coverage < 1.0

    def test_mixed_batch_keeps_going_after_a_failure(self, tiny_text: str) -> None:
        good = document(tiny_text)
        bad = document("nothing", title="BROKEN")
        report = Chunker(ChunkingConfig()).run([bad, good])
        assert len(report.failed) == 1
        assert len(report.parsed) == 1
        assert report.parse_coverage() == 0.5
