"""Content-addressed local cache for fetched source bytes.

Layout, one pair of files per source key::

    <cache_dir>/<sha1(key)>.bin    raw bytes exactly as fetched
    <cache_dir>/<sha1(key)>.json   {key, version, size, sha256, cached_at}

Per-object sidecars rather than one central manifest: a crash mid-run can lose
at most one entry, and two processes ingesting different keys never contend.
Writes go to a temp file and are then ``Path.replace``-d, which is atomic on
both POSIX and Windows, so a torn write can never be read back as valid.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from scriptrag.logging import get_logger
from scriptrag.models import SourceObject

log = get_logger(__name__)

_ENTRY_VERSION = 1


@dataclass(frozen=True, slots=True)
class CacheEntry:
    key: str
    version: str | None
    size: int
    sha256: str
    cached_at: str


class DocumentCache:
    """Disk cache keyed by source key, invalidated by source ``version``.

    A cached entry is only returned when the caller's :class:`SourceObject` has
    the same ``version`` as the entry. An object whose backend reports no
    version (``None``) is treated as always stale, because we have no way to
    know it has not changed.
    """

    def __init__(self, cache_dir: Path, *, enabled: bool = True) -> None:
        self._dir = cache_dir
        self._enabled = enabled
        if self._enabled:
            self._dir.mkdir(parents=True, exist_ok=True)

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def directory(self) -> Path:
        return self._dir

    def _stem(self, key: str) -> str:
        return hashlib.sha1(key.encode("utf-8"), usedforsecurity=False).hexdigest()

    def _paths(self, key: str) -> tuple[Path, Path]:
        stem = self._stem(key)
        return self._dir / f"{stem}.bin", self._dir / f"{stem}.json"

    def get(self, obj: SourceObject) -> bytes | None:
        """Return cached bytes for ``obj``, or ``None`` on a miss or a stale entry."""
        if not self._enabled:
            return None
        blob_path, meta_path = self._paths(obj.key)
        if not (blob_path.is_file() and meta_path.is_file()):
            return None

        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("cache.meta_unreadable", key=obj.key, error=str(exc))
            return None

        if meta.get("entry_version") != _ENTRY_VERSION:
            return None
        if obj.version is None or meta.get("version") != obj.version:
            return None

        try:
            data = blob_path.read_bytes()
        except OSError as exc:
            log.warning("cache.blob_unreadable", key=obj.key, error=str(exc))
            return None

        # Guards against a blob truncated by a crash that predates atomic writes,
        # or corrupted on disk. Cheap relative to a network round trip.
        if hashlib.sha256(data).hexdigest() != meta.get("sha256"):
            log.warning("cache.checksum_mismatch", key=obj.key)
            return None
        return data

    def put(self, obj: SourceObject, data: bytes) -> CacheEntry:
        """Store ``data`` for ``obj`` and return the entry that was written."""
        entry = CacheEntry(
            key=obj.key,
            version=obj.version,
            size=len(data),
            sha256=hashlib.sha256(data).hexdigest(),
            cached_at=datetime.now(UTC).isoformat(),
        )
        if not self._enabled:
            return entry

        blob_path, meta_path = self._paths(obj.key)
        # Blob first: a meta file is only ever visible once its blob is complete.
        _atomic_write_bytes(blob_path, data)
        payload = {"entry_version": _ENTRY_VERSION, **asdict(entry)}
        _atomic_write_bytes(meta_path, json.dumps(payload, indent=2).encode("utf-8"))
        return entry

    def clear(self) -> int:
        """Delete every cached object. Returns the number of entries removed."""
        if not self._enabled or not self._dir.is_dir():
            return 0
        removed = 0
        for meta_path in self._dir.glob("*.json"):
            blob_path = meta_path.with_suffix(".bin")
            blob_path.unlink(missing_ok=True)
            meta_path.unlink()
            removed += 1
        return removed


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_bytes(data)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
