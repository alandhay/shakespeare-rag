from __future__ import annotations

import json
from pathlib import Path

from scriptrag.ingest.cache import DocumentCache
from scriptrag.models import SourceObject


def obj(key: str = "hamlet.txt", version: str | None = "v1") -> SourceObject:
    return SourceObject(key=key, uri=f"file:///{key}", size=4, version=version)


class TestDocumentCache:
    def test_miss_then_hit(self, tmp_path: Path) -> None:
        cache = DocumentCache(tmp_path)
        assert cache.get(obj()) is None
        cache.put(obj(), b"data")
        assert cache.get(obj()) == b"data"

    def test_version_change_invalidates(self, tmp_path: Path) -> None:
        cache = DocumentCache(tmp_path)
        cache.put(obj(version="v1"), b"old")
        assert cache.get(obj(version="v2")) is None

    def test_versionless_object_never_hits(self, tmp_path: Path) -> None:
        # No version means no way to prove freshness, so we must re-fetch.
        cache = DocumentCache(tmp_path)
        cache.put(obj(version=None), b"data")
        assert cache.get(obj(version=None)) is None

    def test_distinct_keys_do_not_collide(self, tmp_path: Path) -> None:
        cache = DocumentCache(tmp_path)
        cache.put(obj("a/hamlet.txt"), b"aaa")
        cache.put(obj("b/hamlet.txt"), b"bbb")
        assert cache.get(obj("a/hamlet.txt")) == b"aaa"
        assert cache.get(obj("b/hamlet.txt")) == b"bbb"

    def test_corrupt_blob_is_a_miss_not_a_crash(self, tmp_path: Path) -> None:
        cache = DocumentCache(tmp_path)
        cache.put(obj(), b"data")
        next(tmp_path.glob("*.bin")).write_bytes(b"tampered")
        assert cache.get(obj()) is None

    def test_unreadable_meta_is_a_miss(self, tmp_path: Path) -> None:
        cache = DocumentCache(tmp_path)
        cache.put(obj(), b"data")
        next(tmp_path.glob("*.json")).write_text("{not json", encoding="utf-8")
        assert cache.get(obj()) is None

    def test_stale_entry_version_is_a_miss(self, tmp_path: Path) -> None:
        cache = DocumentCache(tmp_path)
        cache.put(obj(), b"data")
        meta_path = next(tmp_path.glob("*.json"))
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["entry_version"] = 999
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        assert cache.get(obj()) is None

    def test_disabled_cache_stores_nothing(self, tmp_path: Path) -> None:
        cache = DocumentCache(tmp_path / "nope", enabled=False)
        entry = cache.put(obj(), b"data")
        assert entry.size == 4
        assert cache.get(obj()) is None
        assert not (tmp_path / "nope").exists()

    def test_clear_removes_entries(self, tmp_path: Path) -> None:
        cache = DocumentCache(tmp_path)
        cache.put(obj("a.txt"), b"a")
        cache.put(obj("b.txt"), b"b")
        assert cache.clear() == 2
        assert cache.get(obj("a.txt")) is None

    def test_no_temp_files_left_behind(self, tmp_path: Path) -> None:
        cache = DocumentCache(tmp_path)
        cache.put(obj(), b"data")
        assert list(tmp_path.glob("*.tmp")) == []
