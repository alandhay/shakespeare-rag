"""Domain objects shared across modules.

Kept deliberately free of I/O and of any dependency on boto3, lancedb or typer
so that every layer can import them without pulling in the world.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum


class ChunkKind(StrEnum):
    """What a chunk represents, which is also how it was produced."""

    #: A whole scene that fitted the token budget.
    SCENE = "scene"
    #: One part of a scene too long for the budget, cut on speaker turns.
    SCENE_PART = "scene_part"
    #: A single speech that on its own exceeds the budget. Kept whole: the
    #: brief forbids cutting mid-speech, and a truncated speech is worse than
    #: an oversized chunk.
    OVERSIZED_SPEECH = "oversized_speech"
    #: A block of a poem, which has no act/scene/speaker structure to cut on.
    POEM_PART = "poem_part"


@dataclass(frozen=True, slots=True)
class Chunk:
    """One retrievable passage, with the metadata a query can filter on.

    ``text`` is always a verbatim slice of the parent document between
    ``char_start`` and ``char_end``. That invariant is asserted in the tests: it
    means offsets can be trusted for citation, and that no chunk can contain
    text that was reconstructed, reordered, or silently altered.
    """

    chunk_id: str
    doc_id: str
    #: The work's title. Named `play` because that is what a query filters on.
    play: str
    work_kind: str
    kind: str
    text: str
    char_start: int
    char_end: int
    act: str | None = None
    scene: str | None = None
    location: str | None = None
    characters_present: tuple[str, ...] = ()
    #: Set only when the chunk is exactly one speech.
    speaker: str | None = None
    #: Position of this chunk within its scene, and how many parts that scene
    #: became. ``(0, 1)`` for a scene that was not split.
    part_index: int = 0
    part_count: int = 1
    token_estimate: int = 0

    @property
    def char_count(self) -> int:
        return len(self.text)


class SkipReason(StrEnum):
    """Why a source object did not become a :class:`RawDocument`."""

    EMPTY = "empty"
    TOO_SHORT = "too_short"
    UNDECODABLE = "undecodable"
    FETCH_ERROR = "fetch_error"


@dataclass(frozen=True, slots=True)
class SourceObject:
    """A candidate file as advertised by a :class:`~scriptrag.ingest.sources.DocumentSource`.

    ``key`` is source-relative (an S3 key, or a path relative to the local root)
    and is what the rest of the system uses as a stable identifier. ``version``
    is whatever the backend offers for change detection -- an S3 ETag, or a
    local ``mtime:size`` pair -- and is only ever compared for equality.
    """

    key: str
    uri: str
    size: int
    version: str | None = None


@dataclass(frozen=True, slots=True)
class RawDocument:
    """One work: a single play or poem, ready to be chunked.

    A source file usually maps to one of these, but a container file such as
    Gutenberg's *Complete Works* produces one per work. Downstream code never
    needs to know which happened -- it always sees documents == works.
    """

    doc_id: str
    key: str
    uri: str
    text: str
    #: Work title, from the container's table of contents or the filename stem.
    title: str
    #: "play" gets the act/scene/speaker parser; "poem" takes the fallback path.
    work_kind: str
    #: sha256 of the *decoded and cleaned* text, not of the source bytes.
    text_sha256: str
    byte_size: int
    encoding: str
    fetched_at: datetime
    #: True when the bytes came from the local cache rather than the source.
    from_cache: bool = False
    #: True when Gutenberg licence boilerplate was found and removed.
    boilerplate_stripped: bool = False
    #: Position of this work within its source file. 0/len(text) for whole files.
    char_start: int = 0
    char_end: int = 0
    #: Index of this work within its container; 0 when the file held one work.
    ordinal: int = 0
    #: True when this document was carved out of a multi-work container file.
    from_container: bool = False
    #: Catalogue name from the container's table of contents, when it differs
    #: from the heading. Provenance only -- `title` is the identity.
    toc_title: str | None = None

    @property
    def char_count(self) -> int:
        return len(self.text)


@dataclass(frozen=True, slots=True)
class SkippedDocument:
    """A source object that was deliberately not ingested."""

    key: str
    uri: str
    reason: SkipReason
    detail: str = ""


@dataclass(slots=True)
class IngestReport:
    """Outcome of one ingestion pass. Printed at the end of ``scriptrag ingest``.

    Two different denominators matter here and are deliberately kept apart.
    *File coverage* is how many source objects yielded at least one document;
    *work coverage* is how many works the tables of contents promised that we
    actually located. A run can have perfect file coverage and still have lost
    three plays, and that must be visible.
    """

    documents: list[RawDocument] = field(default_factory=list)
    skipped: list[SkippedDocument] = field(default_factory=list)
    listed: int = 0
    cache_hits: int = 0
    fetched: int = 0
    files_ingested: int = 0
    containers_split: int = 0
    #: TOC entries that could not be found in the body, as (key, title) pairs.
    missing_works: list[tuple[str, str]] = field(default_factory=list)

    @property
    def ingested(self) -> int:
        """Number of documents (works), which may exceed the number of files."""
        return len(self.documents)

    @property
    def coverage(self) -> float:
        """Fraction of listed objects that yielded documents. 1.0 when nothing was listed."""
        return 1.0 if self.listed == 0 else self.files_ingested / self.listed

    @property
    def work_coverage(self) -> float:
        """Fraction of expected works located. 1.0 when nothing went missing."""
        expected = self.ingested + len(self.missing_works)
        return 1.0 if expected == 0 else self.ingested / expected

    def counts_by_kind(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for doc in self.documents:
            counts[doc.work_kind] = counts.get(doc.work_kind, 0) + 1
        return counts

    def skips_by_reason(self) -> dict[SkipReason, int]:
        counts: dict[SkipReason, int] = {}
        for skip in self.skipped:
            counts[skip.reason] = counts.get(skip.reason, 0) + 1
        return counts


@dataclass(slots=True)
class WorkParseResult:
    """Per-work outcome of chunking, for the parse-coverage report."""

    doc_id: str
    title: str
    work_kind: str
    ok: bool
    n_acts: int = 0
    n_scenes: int = 0
    n_speeches: int = 0
    n_chunks: int = 0
    n_split_scenes: int = 0
    n_oversized: int = 0
    n_speakers: int = 0
    #: Fraction of the work's characters that ended up inside some chunk.
    coverage: float = 0.0
    failure: str | None = None


@dataclass(slots=True)
class ChunkReport:
    """Outcome of chunking the whole corpus."""

    chunks: list[Chunk] = field(default_factory=list)
    works: list[WorkParseResult] = field(default_factory=list)

    @property
    def n_chunks(self) -> int:
        return len(self.chunks)

    @property
    def parsed(self) -> list[WorkParseResult]:
        return [w for w in self.works if w.ok]

    @property
    def failed(self) -> list[WorkParseResult]:
        return [w for w in self.works if not w.ok]

    def parse_coverage(self) -> float:
        """Fraction of works that parsed. 1.0 when there were none."""
        return 1.0 if not self.works else len(self.parsed) / len(self.works)

    def by_kind(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for chunk in self.chunks:
            counts[chunk.kind] = counts.get(chunk.kind, 0) + 1
        return counts
