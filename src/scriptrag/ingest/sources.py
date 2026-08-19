"""Document sources: where raw script bytes come from.

Both backends satisfy :class:`DocumentSource`, so ``ingest.service`` never
learns whether it is talking to a disk or to S3. That is what lets the project
run today against ``data/corpus/`` and switch to a bucket by changing one
environment variable.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from scriptrag.config import AWSConfig, SourceConfig
from scriptrag.logging import get_logger
from scriptrag.models import SourceObject

if TYPE_CHECKING:  # pragma: no cover - typing only
    from mypy_boto3_s3.client import S3Client

log = get_logger(__name__)


class SourceError(RuntimeError):
    """Raised when a source cannot be listed at all (bad bucket, missing dir)."""


@runtime_checkable
class DocumentSource(Protocol):
    """Read-only access to a flat namespace of candidate documents."""

    @property
    def description(self) -> str:
        """Human-readable identifier for logs, e.g. ``s3://bucket/prefix``."""
        ...

    def list_objects(self) -> Iterator[SourceObject]:
        """Yield every candidate object. May raise :class:`SourceError`."""
        ...

    def fetch(self, obj: SourceObject) -> bytes:
        """Return the raw bytes of one object. May raise ``OSError``/client errors."""
        ...


class LocalDirectorySource:
    """Reads a directory tree. Keys are POSIX-style paths relative to the root."""

    def __init__(
        self, root: Path, suffixes: tuple[str, ...], *, recursive: bool = True
    ) -> None:
        self._root = root
        self._suffixes = tuple(s.lower() for s in suffixes)
        self._recursive = recursive

    @property
    def description(self) -> str:
        return f"file://{self._root.as_posix()}"

    def list_objects(self) -> Iterator[SourceObject]:
        if not self._root.is_dir():
            msg = f"local source directory does not exist: {self._root}"
            raise SourceError(msg)
        paths = self._root.rglob("*") if self._recursive else self._root.glob("*")
        for path in sorted(paths):
            if not path.is_file() or path.suffix.lower() not in self._suffixes:
                continue
            stat = path.stat()
            yield SourceObject(
                key=path.relative_to(self._root).as_posix(),
                uri=path.resolve().as_uri(),
                size=stat.st_size,
                # No ETag on a filesystem; mtime+size is a serviceable stand-in.
                version=f"{stat.st_mtime_ns}:{stat.st_size}",
            )

    def fetch(self, obj: SourceObject) -> bytes:
        return (self._root / obj.key).read_bytes()


class S3Source:
    """Reads a bucket/prefix. The client is created lazily so that constructing
    a config -- or importing this module in a test -- never touches the network.
    """

    def __init__(self, bucket: str, prefix: str, suffixes: tuple[str, ...], aws: AWSConfig) -> None:
        self._bucket = bucket
        self._prefix = prefix
        self._suffixes = tuple(s.lower() for s in suffixes)
        self._aws = aws
        self._client: S3Client | None = None

    @property
    def description(self) -> str:
        return f"s3://{self._bucket}/{self._prefix}"

    @property
    def client(self) -> S3Client:
        if self._client is None:
            import boto3  # imported here to keep module import free of AWS setup

            session = boto3.Session(
                profile_name=self._aws.profile, region_name=self._aws.region
            )
            self._client = session.client("s3")
        return self._client

    def list_objects(self) -> Iterator[SourceObject]:
        from botocore.exceptions import BotoCoreError, ClientError

        try:
            paginator = self.client.get_paginator("list_objects_v2")
            pages = paginator.paginate(Bucket=self._bucket, Prefix=self._prefix)
            for page in pages:
                for item in page.get("Contents", []):
                    key = item["Key"]
                    if key.endswith("/"):
                        continue
                    if not key.lower().endswith(self._suffixes):
                        continue
                    yield SourceObject(
                        key=key,
                        uri=f"s3://{self._bucket}/{key}",
                        size=int(item.get("Size", 0)),
                        version=str(item.get("ETag", "")).strip('"') or None,
                    )
        except (BotoCoreError, ClientError) as exc:
            msg = f"could not list s3://{self._bucket}/{self._prefix}: {exc}"
            raise SourceError(msg) from exc

    def fetch(self, obj: SourceObject) -> bytes:
        response = self.client.get_object(Bucket=self._bucket, Key=obj.key)
        body: bytes = response["Body"].read()
        return body


def build_source(source_cfg: SourceConfig, aws_cfg: AWSConfig) -> DocumentSource:
    """Construct the source described by config. The one place that branches on ``kind``."""
    if source_cfg.kind == "local":
        return LocalDirectorySource(
            source_cfg.local_dir, source_cfg.suffixes, recursive=source_cfg.recursive
        )
    # SourceConfig's validator guarantees s3_bucket is set when kind == "s3".
    assert source_cfg.s3_bucket is not None
    return S3Source(source_cfg.s3_bucket, source_cfg.s3_prefix, source_cfg.suffixes, aws_cfg)
