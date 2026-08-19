"""End-to-end ingestion against the real committed corpus.

Skipped automatically if the corpus is absent, so the suite still passes on a
checkout without it. No network is involved -- these read local files.

These are the tests that would actually catch a regression in the splitter: the
synthetic fixtures in ``test_works.py`` verify the logic, but only the real
Gutenberg file proves the heuristics survive contact with its quirks (curly
apostrophes in titles, per-work contents blocks, poems interleaved with plays).

Two layouts are exercised, because the system must handle both:

* ``Source/`` -- the original container, read non-recursively so it does not
  pick up its own split output, which lives in a subdirectory.
* ``Source/works/`` -- one file per work, the layout the corpus takes in S3.

The round-trip class then asserts the two agree, which is what makes the
exported files trustworthy as a permanent record rather than a stale copy.
"""

from __future__ import annotations

import json
from itertools import pairwise
from pathlib import Path

import pytest

from scriptrag.chunk import Chunker
from scriptrag.config import CacheConfig, ChunkingConfig, Config, SourceConfig
from scriptrag.ingest import IngestService
from scriptrag.ingest.export import MANIFEST_NAME
from scriptrag.models import ChunkReport, IngestReport

SOURCE = Path(__file__).resolve().parents[1] / "Source"
WORKS = SOURCE / "works"

pytestmark = pytest.mark.skipif(
    not SOURCE.is_dir() or not any(SOURCE.glob("*.txt")),
    reason="corpus not present in Source/",
)

#: The canonical non-dramatic works. If the classifier promotes one of these to
#: a play, or demotes a play to a poem, the chunker would route it wrongly.
EXPECTED_POEMS = {
    "THE SONNETS",
    "A LOVER’S COMPLAINT",
    "THE PASSIONATE PILGRIM",
    "THE PHOENIX AND THE TURTLE",
    "THE RAPE OF LUCRECE",
    "VENUS AND ADONIS",
}


def _ingest(directory: Path, *, recursive: bool) -> IngestReport:
    config = Config(
        source=SourceConfig(kind="local", local_dir=directory, recursive=recursive),
        cache=CacheConfig(enabled=False),
    )
    return IngestService.from_config(config).run()


@pytest.fixture(scope="module")
def report() -> IngestReport:
    """The container, split in memory. Non-recursive: Source/works/ is excluded."""
    return _ingest(SOURCE, recursive=False)


@pytest.fixture(scope="module")
def works_report() -> IngestReport:
    """The exported per-work files, one document each."""
    if not WORKS.is_dir():
        pytest.skip("Source/works/ not exported yet")
    return _ingest(WORKS, recursive=True)


class TestContainer:
    def test_every_toc_entry_is_located(self, report: IngestReport) -> None:
        assert report.missing_works == []
        assert report.work_coverage == 1.0

    def test_container_was_split(self, report: IngestReport) -> None:
        assert report.listed == 1
        assert report.containers_split == 1
        assert report.ingested > 40

    def test_poems_and_plays_are_classified_correctly(self, report: IngestReport) -> None:
        poems = {d.title for d in report.documents if d.work_kind == "poem"}
        assert poems == EXPECTED_POEMS

    def test_expected_plays_are_present(self, report: IngestReport) -> None:
        titles = {d.title for d in report.documents}
        assert "THE TRAGEDY OF HAMLET, PRINCE OF DENMARK" in titles
        assert "THE MERCHANT OF VENICE" in titles
        assert "THE TRAGEDY OF MACBETH" in titles

    def test_doc_ids_are_unique(self, report: IngestReport) -> None:
        ids = [d.doc_id for d in report.documents]
        assert len(ids) == len(set(ids))

    def test_licence_boilerplate_is_gone(self, report: IngestReport) -> None:
        for doc in report.documents:
            assert "START OF THE PROJECT GUTENBERG" not in doc.text
            assert "Section 1. General Terms of Use" not in doc.text

    def test_works_do_not_overlap(self, report: IngestReport) -> None:
        spans = sorted((d.char_start, d.char_end) for d in report.documents)
        for (_, end), (next_start, _) in pairwise(spans):
            assert end <= next_start

    def test_known_lines_land_in_the_right_play(self, report: IngestReport) -> None:
        """Spot-check that content is attributed to the correct work.

        These are the two queries in the brief, so getting them wrong here would
        invalidate the eval before it started.
        """
        by_title = {d.title: d.text for d in report.documents}
        assert "quality of mercy" in by_title["THE MERCHANT OF VENICE"]
        assert "To be, or not to be" in by_title["THE TRAGEDY OF HAMLET, PRINCE OF DENMARK"]


class TestExportedWorks:
    def test_one_document_per_file(self, works_report: IngestReport) -> None:
        assert works_report.listed == works_report.ingested
        assert works_report.skipped == []

    def test_no_container_splitting_is_needed(self, works_report: IngestReport) -> None:
        assert works_report.containers_split == 0

    def test_titles_come_from_the_text_not_the_filename(
        self, works_report: IngestReport
    ) -> None:
        """A filename-derived title would poison the `play` metadata of every chunk."""
        titles = {d.title for d in works_report.documents}
        assert "THE TRAGEDY OF HAMLET, PRINCE OF DENMARK" in titles
        assert not any(title[0].isdigit() for title in titles)

    def test_classification_survives_the_export(self, works_report: IngestReport) -> None:
        poems = {d.title for d in works_report.documents if d.work_kind == "poem"}
        assert poems == EXPECTED_POEMS


class TestRoundTrip:
    """The exported files must be a faithful record, not a drifting copy."""

    def test_same_works_either_way(
        self, report: IngestReport, works_report: IngestReport
    ) -> None:
        assert {d.title for d in report.documents} == {
            d.title for d in works_report.documents
        }

    def test_text_is_byte_identical(
        self, report: IngestReport, works_report: IngestReport
    ) -> None:
        from_container = {d.title: d.text_sha256 for d in report.documents}
        from_files = {d.title: d.text_sha256 for d in works_report.documents}
        assert from_container == from_files

    def test_manifest_matches_what_is_on_disk(self, works_report: IngestReport) -> None:
        manifest = json.loads((WORKS / MANIFEST_NAME).read_text(encoding="utf-8"))
        assert manifest["work_count"] == works_report.ingested

        recorded = {w["filename"]: w["text_sha256"] for w in manifest["works"]}
        actual = {d.key: d.text_sha256 for d in works_report.documents}
        assert recorded == actual, "manifest is stale -- re-run `scriptrag export-works`"


@pytest.fixture(scope="module")
def chunk_report(works_report: IngestReport) -> ChunkReport:
    return Chunker(ChunkingConfig()).run(works_report.documents)


class TestChunkingTheRealCorpus:
    """The tests that would catch a parser regression on real text.

    The synthetic fixtures in ``test_parser.py`` verify the rules; only the
    corpus proves they survive contact with 183,000 lines of Gutenberg.
    """

    def test_every_work_parses(self, chunk_report: ChunkReport) -> None:
        assert chunk_report.failed == []
        assert chunk_report.parse_coverage() == 1.0

    def test_every_play_has_five_or_six_acts(self, chunk_report: ChunkReport) -> None:
        """Shakespeare wrote in five acts; a different count means a parse slip."""
        for work in chunk_report.parsed:
            if work.work_kind == "play":
                assert 5 <= work.n_acts <= 6, f"{work.title} reported {work.n_acts} acts"

    def test_poems_claim_no_dramatic_structure(self, chunk_report: ChunkReport) -> None:
        for work in chunk_report.parsed:
            if work.work_kind == "poem":
                assert work.n_acts == 0
                assert work.n_scenes == 0
                assert work.n_speakers == 0

    def test_every_chunk_is_a_verbatim_slice(
        self, chunk_report: ChunkReport, works_report: IngestReport
    ) -> None:
        """The invariant that makes char offsets trustworthy for citation."""
        by_id = {d.doc_id: d for d in works_report.documents}
        for chunk in chunk_report.chunks:
            document = by_id[chunk.doc_id]
            assert document.text[chunk.char_start : chunk.char_end] == chunk.text

    def test_chunks_never_overlap(self, chunk_report: ChunkReport) -> None:
        by_doc: dict[str, list[tuple[int, int]]] = {}
        for chunk in chunk_report.chunks:
            by_doc.setdefault(chunk.doc_id, []).append((chunk.char_start, chunk.char_end))
        for spans in by_doc.values():
            for (_, end), (next_start, _) in pairwise(sorted(spans)):
                assert end <= next_start

    def test_chunk_ids_are_unique(self, chunk_report: ChunkReport) -> None:
        ids = [c.chunk_id for c in chunk_report.chunks]
        assert len(ids) == len(set(ids))

    def test_text_coverage_is_high_everywhere(self, chunk_report: ChunkReport) -> None:
        """Whatever is not chunked should only ever be front matter."""
        for work in chunk_report.parsed:
            assert work.coverage > 0.90, f"{work.title} only covered {work.coverage:.1%}"

    def test_no_chunk_contains_front_matter(self, chunk_report: ChunkReport) -> None:
        for chunk in chunk_report.chunks:
            assert "Dramatis Person" not in chunk.text

    def test_the_briefs_two_queries_land_in_retrievable_chunks(
        self, chunk_report: ChunkReport
    ) -> None:
        """The lexical and semantic examples from the brief must be findable."""
        mercy = [c for c in chunk_report.chunks if "quality of mercy" in c.text]
        assert len(mercy) == 1
        assert mercy[0].play == "THE MERCHANT OF VENICE"
        assert mercy[0].act == "ACT IV"

        soliloquy = [c for c in chunk_report.chunks if "To be, or not to be" in c.text]
        assert len(soliloquy) == 1
        assert soliloquy[0].play == "THE TRAGEDY OF HAMLET, PRINCE OF DENMARK"

    def test_gower_choruses_survive(self, chunk_report: ChunkReport) -> None:
        """Regression: these sit under a bare act heading and were once dropped."""
        pericles = [c for c in chunk_report.chunks if c.play.startswith("PERICLES")]
        assert any("ancient Gower is come" in c.text for c in pericles)

    def test_the_play_within_a_play_survives(self, chunk_report: ChunkReport) -> None:
        """Regression: the mechanicals' prologue was once dropped entirely."""
        dream = [c for c in chunk_report.chunks if "MIDSUMMER" in c.play]
        assert any("If we offend, it is with our good will" in c.text for c in dream)

    def test_the_chorus_is_a_speaker_not_a_section(self, chunk_report: ChunkReport) -> None:
        """Regression: `CHORUS.` is a cue; treating it as a heading orphaned it."""
        henry = [c for c in chunk_report.chunks if "HENRY THE FIFTH" in c.play]
        assert any("CHORUS" in c.characters_present for c in henry)
        assert all(c.token_estimate > 20 for c in henry)
