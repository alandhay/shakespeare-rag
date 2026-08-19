"""The canonical chunk record on disk, and the fingerprint that identifies it.

Every index is derived from this one file. BM25 reads it, the dense index will
read it, and the golden set will reference its ``chunk_id`` values. Keeping it
as plain JSONL rather than burying chunks inside each index means the corpus
can be grepped, diffed and eyeballed without loading any index at all -- which
matters when a golden query looks wrong and the question is whether the chunk
or the retriever is at fault.

The **fingerprint** is what makes an evaluation run reproducible. It covers
every chunk id and its text, plus the chunking settings that produced them, so
two runs quoting the same fingerprint were unambiguously scored against the
same corpus. It is recorded in the index metadata and will be copied into every
eval result file.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scriptrag.config import ChunkingConfig
from scriptrag.logging import get_logger
from scriptrag.models import Chunk

log = get_logger(__name__)

SCHEMA_VERSION = 1


class IndexNotBuiltError(RuntimeError):
    """Raised when something reads an index that does not exist yet."""


@dataclass(frozen=True, slots=True)
class IndexMeta:
    """Provenance for one built index."""

    schema_version: int
    fingerprint: str
    n_chunks: int
    built_at: str
    chunking: dict[str, Any]
    indexes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "fingerprint": self.fingerprint,
            "n_chunks": self.n_chunks,
            "built_at": self.built_at,
            "chunking": self.chunking,
            "indexes": self.indexes,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> IndexMeta:
        return cls(
            schema_version=int(payload["schema_version"]),
            fingerprint=str(payload["fingerprint"]),
            n_chunks=int(payload["n_chunks"]),
            built_at=str(payload["built_at"]),
            chunking=dict(payload.get("chunking", {})),
            indexes=list(payload.get("indexes", [])),
        )


def fingerprint_chunks(chunks: list[Chunk], chunking: ChunkingConfig) -> str:
    """Stable identifier for "this exact corpus, chunked this exact way".

    Chunk ids alone would not do: they are derived from position, so editing a
    play's text changes what a chunk contains without changing its id. The text
    is therefore hashed too.
    """
    digest = hashlib.sha256()
    digest.update(f"schema={SCHEMA_VERSION}".encode())
    for field in ("max_tokens", "min_tokens", "overlap_turns", "chars_per_token"):
        digest.update(f"{field}={getattr(chunking, field)}".encode())
    for chunk in sorted(chunks, key=lambda c: c.chunk_id):
        digest.update(chunk.chunk_id.encode("utf-8"))
        digest.update(chunk.text.encode("utf-8"))
    return digest.hexdigest()[:16]


def chunk_to_dict(chunk: Chunk) -> dict[str, Any]:
    return {
        "chunk_id": chunk.chunk_id,
        "doc_id": chunk.doc_id,
        "play": chunk.play,
        "work_kind": chunk.work_kind,
        "kind": chunk.kind,
        "act": chunk.act,
        "scene": chunk.scene,
        "location": chunk.location,
        "characters_present": list(chunk.characters_present),
        "speaker": chunk.speaker,
        "char_start": chunk.char_start,
        "char_end": chunk.char_end,
        "part_index": chunk.part_index,
        "part_count": chunk.part_count,
        "token_estimate": chunk.token_estimate,
        "text": chunk.text,
    }


def chunk_from_dict(payload: dict[str, Any]) -> Chunk:
    return Chunk(
        chunk_id=payload["chunk_id"],
        doc_id=payload["doc_id"],
        play=payload["play"],
        work_kind=payload["work_kind"],
        kind=payload["kind"],
        text=payload["text"],
        char_start=int(payload["char_start"]),
        char_end=int(payload["char_end"]),
        act=payload.get("act"),
        scene=payload.get("scene"),
        location=payload.get("location"),
        characters_present=tuple(payload.get("characters_present", ())),
        speaker=payload.get("speaker"),
        part_index=int(payload.get("part_index", 0)),
        part_count=int(payload.get("part_count", 1)),
        token_estimate=int(payload.get("token_estimate", 0)),
    )


class ChunkStore:
    """Reads and writes the chunk record and its metadata."""

    def __init__(self, directory: Path, *, chunks_filename: str, meta_filename: str) -> None:
        self._dir = directory
        self._chunks_path = directory / chunks_filename
        self._meta_path = directory / meta_filename

    @property
    def directory(self) -> Path:
        return self._dir

    @property
    def chunks_path(self) -> Path:
        return self._chunks_path

    @property
    def meta_path(self) -> Path:
        return self._meta_path

    def exists(self) -> bool:
        return self._chunks_path.is_file() and self._meta_path.is_file()

    def write(
        self, chunks: list[Chunk], *, chunking: ChunkingConfig, indexes: list[str]
    ) -> IndexMeta:
        """Write the chunk record and its metadata, returning the metadata."""
        self._dir.mkdir(parents=True, exist_ok=True)

        with self._chunks_path.open("w", encoding="utf-8", newline="\n") as handle:
            for chunk in chunks:
                handle.write(json.dumps(chunk_to_dict(chunk), ensure_ascii=False) + "\n")

        meta = IndexMeta(
            schema_version=SCHEMA_VERSION,
            fingerprint=fingerprint_chunks(chunks, chunking),
            n_chunks=len(chunks),
            built_at=datetime.now(UTC).isoformat(),
            chunking=chunking.model_dump(mode="json"),
            indexes=sorted(indexes),
        )
        self._meta_path.write_text(
            json.dumps(meta.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        log.info(
            "index.store_written",
            path=str(self._chunks_path),
            n_chunks=len(chunks),
            fingerprint=meta.fingerprint,
        )
        return meta

    def read_chunks(self) -> list[Chunk]:
        if not self._chunks_path.is_file():
            msg = f"no chunk record at {self._chunks_path}; run `scriptrag index` first"
            raise IndexNotBuiltError(msg)
        with self._chunks_path.open(encoding="utf-8") as handle:
            return [chunk_from_dict(json.loads(line)) for line in handle if line.strip()]

    def read_meta(self) -> IndexMeta:
        if not self._meta_path.is_file():
            msg = f"no index metadata at {self._meta_path}; run `scriptrag index` first"
            raise IndexNotBuiltError(msg)
        return IndexMeta.from_dict(json.loads(self._meta_path.read_text(encoding="utf-8")))
