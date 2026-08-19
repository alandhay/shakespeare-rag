"""S3 (or local disk) -> cleaned :class:`~scriptrag.models.RawDocument` objects."""

from scriptrag.ingest.cache import DocumentCache
from scriptrag.ingest.export import ExportResult, export_works, work_filename
from scriptrag.ingest.service import IngestService, make_doc_id, slugify
from scriptrag.ingest.sources import (
    DocumentSource,
    LocalDirectorySource,
    S3Source,
    SourceError,
    build_source,
)
from scriptrag.ingest.works import (
    SplitReport,
    Work,
    WorkKind,
    leading_title,
    split_container,
)

__all__ = [
    "DocumentCache",
    "DocumentSource",
    "ExportResult",
    "IngestService",
    "LocalDirectorySource",
    "S3Source",
    "SourceError",
    "SplitReport",
    "Work",
    "WorkKind",
    "build_source",
    "export_works",
    "leading_title",
    "make_doc_id",
    "slugify",
    "split_container",
    "work_filename",
]
