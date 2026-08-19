"""Orchestrates source -> cache -> clean -> split -> :class:`RawDocument`.

The contract that matters here: *one bad file must not take down the batch*.
Every per-object failure is caught, recorded as a :class:`SkippedDocument` with
a reason, and reported at the end. The only exceptions that escape are ones
that make the whole run meaningless -- a source that cannot be listed at all.

One file does not necessarily mean one document. A container such as
Gutenberg's *Complete Works* is split into one document per work, so everything
downstream can assume documents == works regardless of how the corpus is laid
out on disk or in the bucket.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator
from datetime import UTC, datetime

from botocore.exceptions import BotoCoreError, ClientError

from scriptrag.config import Config
from scriptrag.ingest.cache import DocumentCache
from scriptrag.ingest.cleaning import CleanedText, UndecodableError, clean
from scriptrag.ingest.sources import DocumentSource, build_source
from scriptrag.ingest.works import SplitReport, Work, split_container
from scriptrag.logging import get_logger, log_duration
from scriptrag.models import (
    IngestReport,
    RawDocument,
    SkippedDocument,
    SkipReason,
    SourceObject,
)

log = get_logger(__name__)

_NON_SLUG = re.compile(r"[^a-z0-9]+")
#: Long play titles make unwieldy ids; the hash suffix carries the uniqueness.
_MAX_SLUG_CHARS = 48


def slugify(value: str) -> str:
    """Lowercase, punctuation-collapsed form suitable for an identifier."""
    return _NON_SLUG.sub("-", value.lower()).strip("-")


def make_doc_id(key: str, title: str | None = None) -> str:
    """Stable, readable, collision-resistant id for a work.

    Readable because it ends up in chunk ids and therefore in the golden set,
    where ``the-tragedy-of-hamlet-prince-of-denmark-a1b2c3`` is a great deal
    easier to eyeball than a bare hash. The digest covers key *and* title, so
    two works inside one container -- and two files sharing a basename under
    different prefixes -- cannot collide.
    """
    basis = key if title is None else f"{key}\x00{title}"
    stem = title if title is not None else key.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    slug = slugify(stem) or "doc"
    if len(slug) > _MAX_SLUG_CHARS:
        slug = slug[:_MAX_SLUG_CHARS].rstrip("-")
    digest = hashlib.sha1(basis.encode("utf-8"), usedforsecurity=False).hexdigest()[:6]
    return f"{slug}-{digest}"


class IngestService:
    """Fetches, cleans and splits the corpus. Construct via :meth:`from_config`."""

    def __init__(self, source: DocumentSource, cache: DocumentCache, config: Config) -> None:
        self._source = source
        self._cache = cache
        self._config = config

    @classmethod
    def from_config(cls, config: Config) -> IngestService:
        source = build_source(config.source, config.aws)
        cache = DocumentCache(config.cache.dir, enabled=config.cache.enabled)
        return cls(source, cache, config)

    def run(self, *, limit: int | None = None) -> IngestReport:
        """Ingest the whole corpus and return a report. Does not raise per-file."""
        report = IngestReport()
        with log_duration(log, "ingest.run", source=self._source.description) as span:
            for obj in self._iter_objects(limit):
                report.listed += 1
                self._ingest_one(obj, report)
            span["listed"] = report.listed
            span["files_ingested"] = report.files_ingested
            span["works_ingested"] = report.ingested
            span["skipped"] = len(report.skipped)
            span["cache_hits"] = report.cache_hits
            span["missing_works"] = len(report.missing_works)
        return report

    def _iter_objects(self, limit: int | None) -> Iterator[SourceObject]:
        for index, obj in enumerate(self._source.list_objects()):
            if limit is not None and index >= limit:
                log.info("ingest.limit_reached", limit=limit)
                return
            yield obj

    def _ingest_one(self, obj: SourceObject, report: IngestReport) -> None:
        try:
            data, from_cache = self._load_bytes(obj)
        except (OSError, BotoCoreError, ClientError) as exc:
            self._skip(report, obj, SkipReason.FETCH_ERROR, f"{type(exc).__name__}: {exc}")
            return

        if from_cache:
            report.cache_hits += 1
        else:
            report.fetched += 1

        if not data.strip():
            self._skip(report, obj, SkipReason.EMPTY, "zero bytes of content")
            return

        ingest_cfg = self._config.ingest
        try:
            cleaned = clean(
                data,
                encodings=ingest_cfg.encodings,
                strip_boilerplate=ingest_cfg.strip_gutenberg_boilerplate,
                normalise=ingest_cfg.normalise_whitespace,
            )
        except UndecodableError as exc:
            self._skip(report, obj, SkipReason.UNDECODABLE, str(exc))
            return

        if not cleaned.text:
            self._skip(report, obj, SkipReason.EMPTY, "no content after cleaning")
            return
        # The whole file is measured here; individual works are measured below.
        if len(cleaned.text) < ingest_cfg.min_chars:
            self._skip(
                report,
                obj,
                SkipReason.TOO_SHORT,
                f"{len(cleaned.text)} chars < min_chars={ingest_cfg.min_chars}",
            )
            return

        stem = obj.key.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        split = split_container(cleaned.text, fallback_title=stem)
        if split.was_container:
            report.containers_split += 1
            log.info(
                "ingest.container_split",
                key=obj.key,
                toc_titles=len(split.toc_titles),
                works=len(split.works),
                missing=len(split.missing_titles),
            )
        report.missing_works.extend((obj.key, title) for title in split.missing_titles)

        fetched_at = datetime.now(UTC)
        produced = 0
        for work in split.works:
            if self._append_work(report, obj, work, split, cleaned, fetched_at, from_cache):
                produced += 1

        if produced:
            report.files_ingested += 1

    def _append_work(
        self,
        report: IngestReport,
        obj: SourceObject,
        work: Work,
        split: SplitReport,
        cleaned: CleanedText,
        fetched_at: datetime,
        from_cache: bool,
    ) -> bool:
        """Turn one :class:`Work` into a document, or record why it was skipped.

        Returns True when a document was produced.
        """
        from_container = split.was_container
        min_chars = self._config.ingest.min_work_chars
        if len(work.text) < min_chars:
            report.skipped.append(
                SkippedDocument(
                    key=f"{obj.key}#{work.title}",
                    uri=obj.uri,
                    reason=SkipReason.TOO_SHORT,
                    detail=f"{len(work.text)} chars < min_work_chars={min_chars}",
                )
            )
            log.warning(
                "ingest.work_skipped",
                key=obj.key,
                title=work.title,
                reason=SkipReason.TOO_SHORT.value,
                chars=len(work.text),
            )
            return False

        document = RawDocument(
            # A single-work file takes its id from the key alone, so that id is
            # stable if the work is later retitled; a work inside a container
            # has no key of its own and must be identified by title.
            doc_id=make_doc_id(obj.key, work.title if from_container else None),
            key=obj.key,
            uri=obj.uri,
            text=work.text,
            title=work.title,
            work_kind=work.kind.value,
            text_sha256=hashlib.sha256(work.text.encode("utf-8")).hexdigest(),
            byte_size=len(work.text.encode("utf-8")),
            encoding=cleaned.encoding,
            fetched_at=fetched_at,
            from_cache=from_cache,
            boilerplate_stripped=cleaned.boilerplate_stripped,
            char_start=work.char_start,
            char_end=work.char_end,
            ordinal=work.ordinal,
            from_container=from_container,
            toc_title=work.toc_title,
        )
        report.documents.append(document)
        log.debug(
            "ingest.document",
            doc_id=document.doc_id,
            title=document.title,
            kind=document.work_kind,
            chars=document.char_count,
        )
        return True

    def _load_bytes(self, obj: SourceObject) -> tuple[bytes, bool]:
        """Return ``(bytes, came_from_cache)``, consulting the cache first."""
        if not self._config.cache.force_refresh and (cached := self._cache.get(obj)) is not None:
            return cached, True
        data = self._source.fetch(obj)
        self._cache.put(obj, data)
        return data, False

    def _skip(
        self, report: IngestReport, obj: SourceObject, reason: SkipReason, detail: str
    ) -> None:
        report.skipped.append(
            SkippedDocument(key=obj.key, uri=obj.uri, reason=reason, detail=detail)
        )
        log.warning("ingest.skipped", key=obj.key, reason=reason.value, detail=detail)
