from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from conftest import write_script
from scriptrag.config import Config
from scriptrag.ingest.cache import DocumentCache
from scriptrag.ingest.service import IngestService, make_doc_id
from scriptrag.ingest.sources import LocalDirectorySource
from scriptrag.models import SkipReason, SourceObject

PLAY = """*** START OF THE PROJECT GUTENBERG EBOOK HAMLET ***

ACT I.

SCENE I. Elsinore. A platform before the Castle.

BERNARDO.
Who's there?

FRANCISCO.
Nay, answer me. Stand and unfold yourself.

*** END OF THE PROJECT GUTENBERG EBOOK HAMLET ***
licence text that must not survive
"""


class TestMakeDocId:
    def test_is_readable_and_stable(self) -> None:
        assert make_doc_id("plays/Hamlet.txt").startswith("hamlet-")
        assert make_doc_id("plays/Hamlet.txt") == make_doc_id("plays/Hamlet.txt")

    def test_same_basename_in_different_prefixes_does_not_collide(self) -> None:
        assert make_doc_id("a/hamlet.txt") != make_doc_id("b/hamlet.txt")

    def test_punctuation_becomes_a_slug(self) -> None:
        assert make_doc_id("A Midsummer Night's Dream.txt").startswith(
            "a-midsummer-night-s-dream-"
        )


class TestIngestServiceHappyPath:
    def test_ingests_and_cleans(self, config: Config, corpus_dir: Path) -> None:
        write_script(corpus_dir, "hamlet.txt", PLAY)
        report = IngestService.from_config(config).run()

        assert report.listed == 1
        assert report.files_ingested == 1
        assert report.ingested == 1
        assert report.coverage == 1.0
        assert report.containers_split == 0
        doc = report.documents[0]
        assert doc.boilerplate_stripped is True
        assert "licence text" not in doc.text
        assert doc.text.startswith("ACT I.")
        assert doc.from_cache is False

    def test_second_run_hits_the_cache(self, config: Config, corpus_dir: Path) -> None:
        write_script(corpus_dir, "hamlet.txt", PLAY)
        service = IngestService.from_config(config)
        service.run()
        report = service.run()
        assert report.cache_hits == 1
        assert report.fetched == 0
        assert report.documents[0].from_cache is True

    def test_edited_file_bypasses_the_cache(self, config: Config, corpus_dir: Path) -> None:
        write_script(corpus_dir, "hamlet.txt", PLAY)
        IngestService.from_config(config).run()
        write_script(corpus_dir, "hamlet.txt", PLAY.replace("Who's there?", "Who goes there?"))
        report = IngestService.from_config(config).run()
        assert report.cache_hits == 0
        assert "Who goes there?" in report.documents[0].text

    def test_force_refresh_ignores_cache_hits(self, config: Config, corpus_dir: Path) -> None:
        write_script(corpus_dir, "hamlet.txt", PLAY)
        IngestService.from_config(config).run()
        config.cache.force_refresh = True
        report = IngestService.from_config(config).run()
        assert report.cache_hits == 0
        assert report.fetched == 1

    def test_limit_stops_early(self, config: Config, corpus_dir: Path) -> None:
        for name in ("a.txt", "b.txt", "c.txt"):
            write_script(corpus_dir, name, PLAY)
        report = IngestService.from_config(config).run(limit=2)
        assert report.listed == 2


class TestIngestServiceFailureHandling:
    def test_empty_file_is_skipped(self, config: Config, corpus_dir: Path) -> None:
        write_script(corpus_dir, "empty.txt", "   \n\n  ")
        write_script(corpus_dir, "good.txt", PLAY)
        report = IngestService.from_config(config).run()

        assert report.ingested == 1
        assert report.skips_by_reason() == {SkipReason.EMPTY: 1}
        assert report.coverage == 0.5

    def test_short_file_is_skipped(self, config: Config, corpus_dir: Path) -> None:
        config.ingest.min_chars = 500
        write_script(corpus_dir, "stub.txt", "ACT I. Too short to be a play.")
        report = IngestService.from_config(config).run()
        assert report.skips_by_reason() == {SkipReason.TOO_SHORT: 1}

    def test_binary_file_is_skipped_not_fatal(self, config: Config, corpus_dir: Path) -> None:
        (corpus_dir / "image.txt").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00\x01" * 500)
        write_script(corpus_dir, "good.txt", PLAY)
        report = IngestService.from_config(config).run()

        assert report.ingested == 1
        assert report.skips_by_reason() == {SkipReason.UNDECODABLE: 1}

    def test_fetch_error_is_recorded_and_batch_continues(self, config: Config) -> None:
        """A source that blows up on one key must not abort the run."""

        class FlakySource:
            description = "fake://flaky"

            def list_objects(self) -> Iterator[SourceObject]:
                yield SourceObject(key="bad.txt", uri="fake://bad.txt", size=1, version="v1")
                yield SourceObject(key="good.txt", uri="fake://good.txt", size=1, version="v1")

            def fetch(self, obj: SourceObject) -> bytes:
                if obj.key == "bad.txt":
                    raise OSError("connection reset by peer")
                return PLAY.encode("utf-8")

        cache = DocumentCache(config.cache.dir, enabled=False)
        report = IngestService(FlakySource(), cache, config).run()

        assert report.listed == 2
        assert report.ingested == 1
        assert report.skips_by_reason() == {SkipReason.FETCH_ERROR: 1}
        assert "connection reset" in report.skipped[0].detail

    def test_report_coverage_of_empty_source(self, config: Config) -> None:
        report = IngestService.from_config(config).run()
        assert report.listed == 0
        assert report.coverage == 1.0


class TestLocalSourceIntegration:
    def test_service_uses_the_configured_directory(self, config: Config, corpus_dir: Path) -> None:
        service = IngestService.from_config(config)
        assert isinstance(service._source, LocalDirectorySource)
        assert service._source.description.endswith(corpus_dir.as_posix())
