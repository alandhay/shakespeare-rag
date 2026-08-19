"""Writing split works back out to disk as one file per work.

The pipeline does not need this -- ``IngestService`` splits containers in
memory and hands documents straight to the chunker. It exists so the split is
*inspectable and permanent*: forty-four files you can open, diff and grep,
rather than an intermediate state that only exists inside a running process.

It also produces the corpus layout the system will eventually see in
production: one object per work. Exporting and then pointing the source at the
output directory exercises the same code path as an S3 bucket of per-play
objects, with the container splitter reduced to a no-op.

A ``manifest.json`` accompanies the text files and is the actual record of
provenance: which container each work came from, the exact character range it
occupied, its checksum, and the ingest settings in force at the time. The text
files themselves stay pure -- no headers, no provenance comments -- because
anything added to them would be chunked and embedded as if it were dialogue.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from scriptrag.config import IngestConfig
from scriptrag.ingest.service import slugify
from scriptrag.logging import get_logger
from scriptrag.models import RawDocument

log = get_logger(__name__)

MANIFEST_NAME = "manifest.json"
_MANIFEST_SCHEMA_VERSION = 1
#: Keeps filenames comfortably inside path limits once the directory prefix and
#: ordinal are added.
_MAX_SLUG_CHARS = 80


@dataclass(slots=True)
class ExportResult:
    out_dir: Path
    manifest_path: Path
    written: list[Path] = field(default_factory=list)
    #: Pre-existing .txt files in the output directory that this run did not
    #: produce. Reported, never deleted -- silently removing a user's files is
    #: not this command's job.
    orphaned: list[Path] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.written)


def work_filename(document: RawDocument) -> str:
    """Filename for one work: ``NN-slug.txt``.

    The ordinal prefix preserves the order the works appear in the container,
    which is otherwise lost the moment the directory is listed alphabetically.

    This filename becomes the work's identity once the corpus is per-file: the
    document id is derived from it, and document ids end up in the golden set.
    Renaming a file after golden queries are written would orphan them, so the
    scheme is deliberately boring and stable.
    """
    slug = slugify(document.title) or "work"
    if len(slug) > _MAX_SLUG_CHARS:
        slug = slug[:_MAX_SLUG_CHARS].rstrip("-")
    return f"{document.ordinal:02d}-{slug}.txt"


def export_works(
    documents: list[RawDocument],
    out_dir: Path,
    *,
    ingest_config: IngestConfig,
) -> ExportResult:
    """Write one UTF-8 text file per work into ``out_dir``, plus a manifest.

    Existing files are overwritten: the output is derived data, reproducible
    from the container at any time. Files already present that this run did not
    write are reported as orphaned so a renamed or removed work is visible.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    pre_existing = {path.resolve() for path in out_dir.glob("*.txt")}

    result = ExportResult(out_dir=out_dir, manifest_path=out_dir / MANIFEST_NAME)
    entries: list[dict[str, object]] = []

    for document in documents:
        path = out_dir / work_filename(document)
        if path.resolve() in {p.resolve() for p in result.written}:
            # Two works slugging to the same name would silently clobber one
            # another; the ordinal prefix makes this near-impossible, but a
            # corrupted split should fail loudly rather than lose a play.
            msg = f"duplicate export filename {path.name} for {document.title!r}"
            raise ValueError(msg)

        # newline="\n" so the committed corpus is identical on every platform;
        # Windows' native CRLF would otherwise change every checksum.
        path.write_text(document.text, encoding="utf-8", newline="\n")
        result.written.append(path)

        entries.append(
            {
                "ordinal": document.ordinal,
                "filename": path.name,
                "title": document.title,
                "toc_title": document.toc_title,
                "work_kind": document.work_kind,
                "chars": document.char_count,
                "text_sha256": document.text_sha256,
                "source_key": document.key,
                "source_char_start": document.char_start,
                "source_char_end": document.char_end,
                "from_container": document.from_container,
            }
        )

    result.orphaned = sorted(pre_existing - {p.resolve() for p in result.written})

    manifest = {
        "schema_version": _MANIFEST_SCHEMA_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "work_count": len(entries),
        # The settings that shaped this text. Without them the checksums below
        # are unreproducible -- flipping boilerplate stripping changes every one.
        "ingest_settings": {
            "strip_gutenberg_boilerplate": ingest_config.strip_gutenberg_boilerplate,
            "normalise_whitespace": ingest_config.normalise_whitespace,
            "min_work_chars": ingest_config.min_work_chars,
        },
        "works": entries,
    }
    result.manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    log.info(
        "export.complete",
        out_dir=str(out_dir),
        written=len(result.written),
        orphaned=len(result.orphaned),
    )
    if result.orphaned:
        log.warning(
            "export.orphaned_files",
            count=len(result.orphaned),
            files=[p.name for p in result.orphaned],
        )
    return result
