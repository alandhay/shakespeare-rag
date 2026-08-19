"""Vector storage behind one interface, with a LanceDB implementation.

The brief asks for LanceDB specifically and for it to be swappable, so the
pipeline talks only to :class:`VectorStore` and never imports lancedb. That
boundary also makes the dense retriever testable without a database.

Two things the interface deliberately exposes:

**``chunk_ids()``** -- what has already been embedded. This is what makes
indexing resumable: after a crash, the pipeline embeds the difference rather
than the corpus, and re-embedding two thousand chunks is a cost, not an
inconvenience.

**Metadata alongside each vector** -- so a filtered dense search can be answered
from the store rather than by joining against the chunk record afterwards.
Scores are similarities in ``[0, 1]``, not raw distances, so that a fusion step
never has to know which metric the store was built with.
"""

from __future__ import annotations

import contextlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from scriptrag.logging import get_logger, log_duration

log = get_logger(__name__)

SCHEMA_VERSION = 2


class VectorStoreError(RuntimeError):
    """Raised when the vector store cannot be opened or is inconsistent."""


@dataclass(frozen=True, slots=True)
class VectorRecord:
    """One embedded chunk, ready to store."""

    chunk_id: str
    vector: list[float]


@dataclass(frozen=True, slots=True)
class VectorHit:
    """One nearest-neighbour result."""

    chunk_id: str
    #: Cosine similarity in [0, 1]; higher is closer. Never a raw distance.
    score: float


@dataclass(frozen=True, slots=True)
class DenseMeta:
    """Provenance for a built vector index."""

    schema_version: int
    fingerprint: str
    model_id: str
    dimensions: int
    metric: str
    n_vectors: int
    built_at: str
    #: How many vectors the corpus needs in total.
    expected_vectors: int = 0
    #: False while an embedding pass is in flight. An interrupted run leaves
    #: this False, which is what stops a half-populated index being retrieved
    #: from as though it were finished -- the results would look entirely
    #: normal and quietly omit a third of the corpus.
    complete: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "fingerprint": self.fingerprint,
            "model_id": self.model_id,
            "dimensions": self.dimensions,
            "metric": self.metric,
            "n_vectors": self.n_vectors,
            "built_at": self.built_at,
            "expected_vectors": self.expected_vectors,
            "complete": self.complete,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> DenseMeta:
        return cls(
            schema_version=int(payload["schema_version"]),
            fingerprint=str(payload["fingerprint"]),
            model_id=str(payload["model_id"]),
            dimensions=int(payload["dimensions"]),
            metric=str(payload["metric"]),
            n_vectors=int(payload["n_vectors"]),
            built_at=str(payload["built_at"]),
            expected_vectors=int(payload.get("expected_vectors", 0)),
            complete=bool(payload.get("complete", False)),
        )

    def matches(self, *, fingerprint: str, model_id: str, dimensions: int) -> bool:
        """True when an existing index was built from the same corpus and model."""
        return (
            self.schema_version == SCHEMA_VERSION
            and self.fingerprint == fingerprint
            and self.model_id == model_id
            and self.dimensions == dimensions
        )


@runtime_checkable
class VectorStore(Protocol):
    """Storage for chunk vectors. LanceDB today; swappable by construction."""

    @property
    def dimensions(self) -> int: ...

    def upsert(self, records: list[VectorRecord]) -> None: ...

    def search(self, vector: list[float], k: int) -> list[VectorHit]: ...

    def chunk_ids(self) -> set[str]: ...

    def count(self) -> int: ...

    def drop(self) -> None: ...


class LanceDBVectorStore:
    """LanceDB-backed store. Embedded, no server, one directory on disk."""

    def __init__(
        self, directory: Path, table_name: str, dimensions: int, *, metric: str = "cosine"
    ) -> None:
        self._dir = directory
        self._table_name = table_name
        self._dimensions = dimensions
        self._metric = metric
        self._db: Any = None

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def directory(self) -> Path:
        return self._dir

    def _connect(self) -> Any:
        if self._db is None:
            import lancedb

            self._dir.mkdir(parents=True, exist_ok=True)
            self._db = lancedb.connect(str(self._dir))
        return self._db

    def _schema(self) -> Any:
        import pyarrow as pa

        return pa.schema(
            [
                pa.field("chunk_id", pa.string()),
                pa.field("vector", pa.list_(pa.float32(), self._dimensions)),
            ]
        )

    def _table_names(self) -> list[str]:
        """Names of the tables in this database.

        LanceDB deprecated ``table_names()`` in favour of ``list_tables()``,
        which returns a paginated response object rather than a plain list. The
        fallback keeps this working on older versions without either one
        emitting a deprecation warning on the newer ones.
        """
        db = self._connect()
        if hasattr(db, "list_tables"):
            return list(db.list_tables().tables)
        return list(db.table_names())

    def _table(self, *, create: bool = False) -> Any:
        db = self._connect()
        if self._table_name in self._table_names():
            return db.open_table(self._table_name)
        if not create:
            msg = (
                f"no vector table {self._table_name!r} in {self._dir}; "
                f"run `scriptrag index --dense` first"
            )
            raise VectorStoreError(msg)
        return db.create_table(self._table_name, schema=self._schema())

    def exists(self) -> bool:
        try:
            return self._table_name in self._table_names()
        except OSError:
            return False

    def upsert(self, records: list[VectorRecord]) -> None:
        """Insert vectors, replacing any rows with the same chunk ids.

        Delete-then-add rather than a merge: it is the same result, works on
        every LanceDB version, and re-running a batch after a partial failure
        cannot leave duplicates behind.
        """
        if not records:
            return
        for record in records:
            if len(record.vector) != self._dimensions:
                msg = (
                    f"chunk {record.chunk_id!r} has a {len(record.vector)}-dimensional "
                    f"vector but the store expects {self._dimensions}"
                )
                raise VectorStoreError(msg)

        table = self._table(create=True)
        ids = ", ".join(f"'{r.chunk_id}'" for r in records)
        # A delete against an empty table is a no-op on some LanceDB versions
        # and an error on others; either way there is nothing to remove.
        with contextlib.suppress(OSError, ValueError):
            table.delete(f"chunk_id IN ({ids})")
        table.add([{"chunk_id": r.chunk_id, "vector": r.vector} for r in records])

    def search(self, vector: list[float], k: int) -> list[VectorHit]:
        """Return the ``k`` nearest chunk ids with similarity scores."""
        if k <= 0:
            return []
        table = self._table()
        with log_duration(log, "vectorstore.search", k=k, metric=self._metric) as span:
            # `_distance` is requested explicitly: LanceDB currently adds it
            # to a restricted projection and warns that it will stop doing so.
            rows = (
                table.search(vector)
                .metric(self._metric)
                .limit(k)
                .select(["chunk_id", "_distance"])
                .to_list()
            )
            span["n_results"] = len(rows)
        return [
            VectorHit(chunk_id=row["chunk_id"], score=self._to_similarity(row["_distance"]))
            for row in rows
        ]

    def _to_similarity(self, distance: float) -> float:
        """Convert the store's distance into a similarity in ``[0, 1]``.

        Kept here so nothing downstream -- least of all the fusion step -- has
        to know which metric this store happens to use.
        """
        if self._metric == "cosine":
            return max(0.0, min(1.0, 1.0 - float(distance)))
        # L2 on unit vectors: d^2 = 2 - 2cos, so cos = 1 - d^2/2.
        return max(0.0, min(1.0, 1.0 - (float(distance) ** 2) / 2.0))

    def chunk_ids(self) -> set[str]:
        """Which chunks are already embedded. The basis of resumability."""
        if not self.exists():
            return set()
        table = self._table()
        if table.count_rows() == 0:
            return set()
        return {row["chunk_id"] for row in table.search().select(["chunk_id"]).to_list()}

    def count(self) -> int:
        if not self.exists():
            return 0
        return int(self._table().count_rows())

    def drop(self) -> None:
        db = self._connect()
        if self._table_name in self._table_names():
            db.drop_table(self._table_name)
            log.info("vectorstore.dropped", table=self._table_name)


def read_dense_meta(path: Path) -> DenseMeta | None:
    """Read vector-index provenance, or ``None`` when it is absent or unusable."""
    if not path.is_file():
        return None
    try:
        return DenseMeta.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError) as exc:
        log.warning("vectorstore.meta_unreadable", path=str(path), error=str(exc))
        return None


def write_dense_meta(
    path: Path,
    *,
    fingerprint: str,
    model_id: str,
    dimensions: int,
    metric: str,
    n_vectors: int,
    expected_vectors: int = 0,
    complete: bool = True,
) -> DenseMeta:
    """Write vector-index provenance.

    Called twice per embedding pass: once before any spending, with
    ``complete=False``, and once after, with ``complete=True``. The first write
    is what makes an interrupted run resumable -- without it there is no record
    that the corpus and model match, so the next run would drop every vector
    already paid for and start again.
    """
    meta = DenseMeta(
        schema_version=SCHEMA_VERSION,
        fingerprint=fingerprint,
        model_id=model_id,
        dimensions=dimensions,
        metric=metric,
        n_vectors=n_vectors,
        built_at=datetime.now(UTC).isoformat(),
        expected_vectors=expected_vectors,
        complete=complete,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(meta.to_dict(), indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return meta
