from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from scriptrag.config import AWSConfig, SourceConfig
from scriptrag.ingest.sources import (
    LocalDirectorySource,
    S3Source,
    SourceError,
    build_source,
)


class TestLocalDirectorySource:
    def test_lists_only_matching_suffixes_recursively(self, tmp_path: Path) -> None:
        (tmp_path / "nested").mkdir()
        (tmp_path / "hamlet.txt").write_text("a", encoding="utf-8")
        (tmp_path / "nested" / "lear.txt").write_text("b", encoding="utf-8")
        (tmp_path / "notes.md").write_text("c", encoding="utf-8")

        keys = [o.key for o in LocalDirectorySource(tmp_path, (".txt",)).list_objects()]
        assert keys == ["hamlet.txt", "nested/lear.txt"]

    def test_suffix_match_is_case_insensitive(self, tmp_path: Path) -> None:
        (tmp_path / "MACBETH.TXT").write_text("a", encoding="utf-8")
        keys = [o.key for o in LocalDirectorySource(tmp_path, (".txt",)).list_objects()]
        assert keys == ["MACBETH.TXT"]

    def test_version_changes_when_content_changes(self, tmp_path: Path) -> None:
        path = tmp_path / "hamlet.txt"
        path.write_text("a", encoding="utf-8")
        source = LocalDirectorySource(tmp_path, (".txt",))
        before = next(iter(source.list_objects())).version
        path.write_text("a much longer body", encoding="utf-8")
        after = next(iter(source.list_objects())).version
        assert before != after

    def test_fetch_returns_bytes(self, tmp_path: Path) -> None:
        (tmp_path / "hamlet.txt").write_text("HAMLET.", encoding="utf-8")
        source = LocalDirectorySource(tmp_path, (".txt",))
        obj = next(iter(source.list_objects()))
        assert source.fetch(obj) == b"HAMLET."

    def test_missing_directory_raises_source_error(self, tmp_path: Path) -> None:
        source = LocalDirectorySource(tmp_path / "absent", (".txt",))
        with pytest.raises(SourceError, match="does not exist"):
            list(source.list_objects())


class FakePaginator:
    def __init__(self, pages: list[dict[str, Any]]) -> None:
        self._pages = pages

    def paginate(self, **_: Any) -> list[dict[str, Any]]:
        return self._pages


class FakeS3Client:
    """Stands in for a boto3 S3 client. No network, no moto dependency."""

    def __init__(self, pages: list[dict[str, Any]], bodies: dict[str, bytes]) -> None:
        self._pages = pages
        self._bodies = bodies

    def get_paginator(self, _name: str) -> FakePaginator:
        return FakePaginator(self._pages)

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:  # noqa: N803
        class _Body:
            def __init__(self, data: bytes) -> None:
                self._data = data

            def read(self) -> bytes:
                return self._data

        return {"Body": _Body(self._bodies[Key])}


class TestS3Source:
    def _source(self, pages: list[dict[str, Any]], bodies: dict[str, bytes]) -> S3Source:
        source = S3Source("bucket", "plays/", (".txt",), AWSConfig())
        # Inject the stub so the lazy boto3 client is never constructed.
        source._client = FakeS3Client(pages, bodies)  # type: ignore[assignment]
        return source

    def test_paginates_and_filters(self) -> None:
        pages = [
            {
                "Contents": [
                    {"Key": "plays/hamlet.txt", "Size": 10, "ETag": '"abc"'},
                    {"Key": "plays/cover.jpg", "Size": 99, "ETag": '"def"'},
                    {"Key": "plays/", "Size": 0, "ETag": '"dir"'},
                ]
            },
            {"Contents": [{"Key": "plays/lear.txt", "Size": 20, "ETag": '"ghi"'}]},
        ]
        objects = list(self._source(pages, {}).list_objects())
        assert [o.key for o in objects] == ["plays/hamlet.txt", "plays/lear.txt"]
        assert objects[0].version == "abc"
        assert objects[0].uri == "s3://bucket/plays/hamlet.txt"

    def test_empty_bucket_yields_nothing(self) -> None:
        assert list(self._source([{}], {}).list_objects()) == []

    def test_fetch_reads_body(self) -> None:
        pages = [{"Contents": [{"Key": "plays/hamlet.txt", "Size": 7, "ETag": '"abc"'}]}]
        source = self._source(pages, {"plays/hamlet.txt": b"HAMLET."})
        obj = next(iter(source.list_objects()))
        assert source.fetch(obj) == b"HAMLET."


class TestBuildSource:
    def test_builds_local(self, tmp_path: Path) -> None:
        cfg = SourceConfig(kind="local", local_dir=tmp_path)
        assert isinstance(build_source(cfg, AWSConfig()), LocalDirectorySource)

    def test_builds_s3(self) -> None:
        cfg = SourceConfig(kind="s3", s3_bucket="b", s3_prefix="p/")
        source = build_source(cfg, AWSConfig())
        assert isinstance(source, S3Source)
        assert source.description == "s3://b/p/"

    def test_s3_without_bucket_is_rejected_at_config_time(self) -> None:
        with pytest.raises(ValueError, match="s3_bucket is unset"):
            SourceConfig(kind="s3")
