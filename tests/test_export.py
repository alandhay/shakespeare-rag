"""Tests for exporting split works to disk as one file per work."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from scriptrag.config import IngestConfig
from scriptrag.ingest.export import MANIFEST_NAME, export_works, work_filename
from scriptrag.models import RawDocument

INGEST_CONFIG = IngestConfig()


def doc(
    ordinal: int = 0,
    title: str = "THE TRAGEDY OF HAMLET, PRINCE OF DENMARK",
    text: str = "ACT I.\n\nHAMLET.\nWords, words, words.\n",
    kind: str = "play",
) -> RawDocument:
    return RawDocument(
        doc_id=f"doc-{ordinal}",
        key="complete-works.txt",
        uri="file:///complete-works.txt",
        text=text,
        title=title,
        work_kind=kind,
        text_sha256="deadbeef",
        byte_size=len(text),
        encoding="utf-8",
        fetched_at=datetime.now(UTC),
        char_start=100,
        char_end=100 + len(text),
        ordinal=ordinal,
        from_container=True,
    )


class TestWorkFilename:
    def test_ordinal_prefix_preserves_container_order(self) -> None:
        assert work_filename(doc(ordinal=7)).startswith("07-")
        assert work_filename(doc(ordinal=41)).startswith("41-")

    def test_title_is_slugified(self) -> None:
        assert work_filename(doc(ordinal=7)) == (
            "07-the-tragedy-of-hamlet-prince-of-denmark.txt"
        )

    def test_curly_apostrophes_survive_slugging(self) -> None:
        name = work_filename(doc(ordinal=1, title="ALL’S WELL THAT ENDS WELL"))
        assert name == "01-all-s-well-that-ends-well.txt"

    def test_absurdly_long_title_is_truncated(self) -> None:
        name = work_filename(doc(ordinal=0, title="A " * 200))
        assert len(name) < 100
        assert name.endswith(".txt")

    def test_untitled_work_still_gets_a_name(self) -> None:
        assert work_filename(doc(ordinal=0, title="!!!")) == "00-work.txt"


class TestExportWorks:
    def test_writes_one_file_per_work(self, tmp_path: Path) -> None:
        docs = [doc(ordinal=i) for i in range(3)]
        result = export_works(docs, tmp_path, ingest_config=INGEST_CONFIG)

        assert result.count == 3
        assert len(list(tmp_path.glob("*.txt"))) == 3

    def test_file_content_is_the_work_text_verbatim(self, tmp_path: Path) -> None:
        source = doc(text="ACT I.\n\nHAMLET.\nTo be, or not to be.\n")
        export_works([source], tmp_path, ingest_config=INGEST_CONFIG)
        written = next(tmp_path.glob("*.txt")).read_text(encoding="utf-8")
        assert written == source.text

    def test_no_provenance_header_is_added_to_the_text(self, tmp_path: Path) -> None:
        """Anything prepended would be chunked and embedded as if it were dialogue."""
        export_works([doc()], tmp_path, ingest_config=INGEST_CONFIG)
        written = next(tmp_path.glob("*.txt")).read_text(encoding="utf-8")
        assert written.startswith("ACT I.")

    def test_line_endings_are_lf_on_every_platform(self, tmp_path: Path) -> None:
        # The corpus is committed; CRLF would change every checksum on Windows.
        export_works([doc()], tmp_path, ingest_config=INGEST_CONFIG)
        assert b"\r\n" not in next(tmp_path.glob("*.txt")).read_bytes()

    def test_creates_the_output_directory(self, tmp_path: Path) -> None:
        target = tmp_path / "nested" / "works"
        export_works([doc()], target, ingest_config=INGEST_CONFIG)
        assert target.is_dir()

    def test_rerun_overwrites_rather_than_duplicating(self, tmp_path: Path) -> None:
        export_works([doc()], tmp_path, ingest_config=INGEST_CONFIG)
        result = export_works([doc()], tmp_path, ingest_config=INGEST_CONFIG)
        assert len(list(tmp_path.glob("*.txt"))) == 1
        assert result.orphaned == []

    def test_stale_file_is_reported_not_deleted(self, tmp_path: Path) -> None:
        """A work removed from the container leaves a file behind; say so."""
        stale = tmp_path / "99-a-removed-play.txt"
        stale.write_text("old", encoding="utf-8")

        result = export_works([doc()], tmp_path, ingest_config=INGEST_CONFIG)

        assert [p.name for p in result.orphaned] == ["99-a-removed-play.txt"]
        assert stale.exists(), "orphaned files must not be silently deleted"


class TestManifest:
    def _manifest(self, tmp_path: Path) -> dict[str, Any]:
        docs = [doc(ordinal=0), doc(ordinal=1, title="VENUS AND ADONIS", kind="poem")]
        export_works(docs, tmp_path, ingest_config=INGEST_CONFIG)
        loaded: dict[str, Any] = json.loads(
            (tmp_path / MANIFEST_NAME).read_text(encoding="utf-8")
        )
        return loaded

    def test_records_every_work(self, tmp_path: Path) -> None:
        manifest = self._manifest(tmp_path)
        assert manifest["work_count"] == 2
        assert len(manifest["works"]) == 2

    def test_records_provenance_back_to_the_container(self, tmp_path: Path) -> None:
        entry = self._manifest(tmp_path)["works"][0]
        assert entry["source_key"] == "complete-works.txt"
        assert entry["source_char_start"] == 100
        assert entry["from_container"] is True
        assert entry["text_sha256"] == "deadbeef"

    def test_records_the_settings_that_shaped_the_text(self, tmp_path: Path) -> None:
        """Without these the checksums are unreproducible."""
        settings = self._manifest(tmp_path)["ingest_settings"]
        assert settings["strip_gutenberg_boilerplate"] is True
        assert settings["normalise_whitespace"] is True

    def test_records_work_kind(self, tmp_path: Path) -> None:
        kinds = {w["title"]: w["work_kind"] for w in self._manifest(tmp_path)["works"]}
        assert kinds["VENUS AND ADONIS"] == "poem"

    def test_filenames_match_what_was_written(self, tmp_path: Path) -> None:
        manifest = self._manifest(tmp_path)
        on_disk = {p.name for p in tmp_path.glob("*.txt")}
        assert {w["filename"] for w in manifest["works"]} == on_disk

    def test_unicode_titles_are_not_escaped(self, tmp_path: Path) -> None:
        export_works(
            [doc(title="ALL’S WELL THAT ENDS WELL")], tmp_path, ingest_config=INGEST_CONFIG
        )
        raw = (tmp_path / MANIFEST_NAME).read_text(encoding="utf-8")
        assert "ALL’S WELL" in raw


class TestEmptyExport:
    def test_no_documents_still_writes_a_manifest(self, tmp_path: Path) -> None:
        result = export_works([], tmp_path, ingest_config=INGEST_CONFIG)
        assert result.count == 0
        manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
        assert manifest["work_count"] == 0


@pytest.mark.parametrize("kind", ["play", "poem"])
def test_both_kinds_export(tmp_path: Path, kind: str) -> None:
    result = export_works([doc(kind=kind)], tmp_path, ingest_config=INGEST_CONFIG)
    assert result.count == 1
