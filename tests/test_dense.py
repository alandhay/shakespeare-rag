"""Tests for embedding, vector storage and dense retrieval.

**No network.** Bedrock is stubbed with a fake client injected into the
embedder, so the suite exercises the batching, retry and response-validation
logic without a call leaving the machine or costing anything.
"""

from __future__ import annotations

import json
import math
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest
from botocore.exceptions import ClientError, EndpointConnectionError

from conftest import make_chunk
from scriptrag.config import AWSConfig, ChunkingConfig, Config, IndexConfig
from scriptrag.index.embed import (
    BedrockCohereEmbedder,
    Embedder,
    EmbeddingError,
    batched,
)
from scriptrag.index.service import IndexService
from scriptrag.index.vectorstore import (
    SCHEMA_VERSION,
    DenseMeta,
    LanceDBVectorStore,
    VectorHit,
    VectorRecord,
    VectorStore,
    VectorStoreError,
    read_dense_meta,
    write_dense_meta,
)
from scriptrag.models import Chunk
from scriptrag.retrieve.dense import DenseRetriever

DIMS = 4


def unit(values: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in values)) or 1.0
    return [v / norm for v in values]


class FakeBody:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def read(self) -> bytes:
        return json.dumps(self._payload).encode()


class FakeBedrockClient:
    """Records what it was asked and replays scripted responses."""

    def __init__(self, dims: int = DIMS, errors: list[Exception] | None = None) -> None:
        self.dims = dims
        self.errors = list(errors or [])
        self.requests: list[dict[str, Any]] = []

    def invoke_model(self, *, modelId: str, body: str) -> dict[str, Any]:  # noqa: N803
        payload = json.loads(body)
        self.requests.append({"modelId": modelId, **payload})
        if self.errors:
            raise self.errors.pop(0)
        n = len(payload["texts"])
        return {"body": FakeBody({"embeddings": [[0.1] * self.dims for _ in range(n)]})}


def throttle() -> ClientError:
    return ClientError(
        {"Error": {"Code": "ThrottlingException", "Message": "slow down"}}, "InvokeModel"
    )


def denied() -> ClientError:
    return ClientError(
        {"Error": {"Code": "AccessDeniedException", "Message": "no access"}}, "InvokeModel"
    )


def embedder_with(
    client: FakeBedrockClient, **overrides: Any
) -> BedrockCohereEmbedder:
    config = IndexConfig(
        embed_dimensions=DIMS,
        embed_batch_size=overrides.pop("batch_size", 2),
        embed_max_retries=overrides.pop("retries", 3),
        embed_base_backoff_seconds=0.0,
        embed_max_backoff_seconds=0.0,
        **overrides,
    )
    embedder = BedrockCohereEmbedder(config, AWSConfig())
    embedder._client = client  # type: ignore[assignment]
    return embedder


class FakeEmbedder:
    """Deterministic embeddings from text, for retriever and pipeline tests."""

    model_id = "fake-model"
    dimensions = DIMS

    def __init__(self, vectors: dict[str, list[float]] | None = None) -> None:
        self.vectors = vectors or {}
        self.document_calls = 0
        self.query_calls = 0

    def _vector(self, text: str) -> list[float]:
        if text in self.vectors:
            return self.vectors[text]
        # Stable pseudo-embedding: character sums per dimension.
        buckets = [0.0] * DIMS
        for index, char in enumerate(text):
            buckets[index % DIMS] += ord(char)
        return unit(buckets)

    def embed_documents(self, texts: Any) -> list[list[float]]:
        self.document_calls += 1
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls += 1
        return self._vector(text)


class InMemoryVectorStore:
    """A VectorStore that needs no database, for retriever tests."""

    def __init__(self, dimensions: int = DIMS) -> None:
        self._dimensions = dimensions
        self._vectors: dict[str, list[float]] = {}

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def upsert(self, records: list[VectorRecord]) -> None:
        for record in records:
            self._vectors[record.chunk_id] = record.vector

    def search(self, vector: list[float], k: int) -> list[VectorHit]:
        scored = [
            VectorHit(chunk_id=cid, score=sum(a * b for a, b in zip(vector, vec, strict=True)))
            for cid, vec in self._vectors.items()
        ]
        scored.sort(key=lambda hit: -hit.score)
        return scored[:k]

    def chunk_ids(self) -> set[str]:
        return set(self._vectors)

    def count(self) -> int:
        return len(self._vectors)

    def drop(self) -> None:
        self._vectors.clear()


# ------------------------------------------------------------------ batching --


class TestBatched:
    def test_splits_evenly(self) -> None:
        assert list(batched(["a", "b", "c", "d"], 2)) == [["a", "b"], ["c", "d"]]

    def test_final_batch_may_be_short(self) -> None:
        assert list(batched(["a", "b", "c"], 2)) == [["a", "b"], ["c"]]

    def test_batch_larger_than_input(self) -> None:
        assert list(batched(["a"], 96)) == [["a"]]

    def test_empty_input(self) -> None:
        assert list(batched([], 3)) == []

    def test_non_positive_size_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="must be positive"):
            list(batched(["a"], 0))


# ----------------------------------------------------------------- embedder --


class TestBedrockCohereEmbedder:
    def test_embeds_documents(self) -> None:
        client = FakeBedrockClient()
        vectors = embedder_with(client).embed_documents(["one", "two"])
        assert len(vectors) == 2
        assert all(len(v) == DIMS for v in vectors)

    def test_respects_the_batch_size(self) -> None:
        client = FakeBedrockClient()
        embedder_with(client, batch_size=2).embed_documents(["a", "b", "c", "d", "e"])
        assert [len(r["texts"]) for r in client.requests] == [2, 2, 1]

    def test_documents_and_queries_use_different_input_types(self) -> None:
        """Cohere v3 is asymmetric; one type for both is quietly much worse."""
        client = FakeBedrockClient()
        embedder = embedder_with(client)
        embedder.embed_documents(["a"])
        embedder.embed_query("a")

        assert client.requests[0]["input_type"] == "search_document"
        assert client.requests[1]["input_type"] == "search_query"

    def test_truncation_is_requested(self) -> None:
        client = FakeBedrockClient()
        embedder_with(client).embed_documents(["a"])
        assert client.requests[0]["truncate"] == "END"

    def test_embedding_nothing_makes_no_calls(self) -> None:
        client = FakeBedrockClient()
        assert embedder_with(client).embed_documents([]) == []
        assert client.requests == []

    def test_query_returns_a_single_vector(self) -> None:
        vector = embedder_with(FakeBedrockClient()).embed_query("mercy")
        assert len(vector) == DIMS

    def test_counters_track_usage(self) -> None:
        embedder = embedder_with(FakeBedrockClient(), batch_size=2)
        embedder.embed_documents(["a", "b", "c"])
        assert embedder.calls == 2
        assert embedder.texts_embedded == 3


class TestEmbedderRetries:
    def test_retries_a_throttle_then_succeeds(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("time.sleep", lambda _: None)
        client = FakeBedrockClient(errors=[throttle(), throttle()])
        vectors = embedder_with(client, retries=5).embed_documents(["a"])
        assert len(vectors) == 1
        assert len(client.requests) == 3

    def test_gives_up_after_the_retry_budget(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("time.sleep", lambda _: None)
        client = FakeBedrockClient(errors=[throttle()] * 5)
        with pytest.raises(EmbeddingError, match="after 3 attempts"):
            embedder_with(client, retries=3).embed_documents(["a"])

    def test_a_non_retryable_error_fails_immediately(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Access denied will fail identically six backoffs later."""
        monkeypatch.setattr("time.sleep", lambda _: None)
        client = FakeBedrockClient(errors=[denied()])
        with pytest.raises(EmbeddingError, match="AccessDeniedException"):
            embedder_with(client, retries=5).embed_documents(["a"])
        assert len(client.requests) == 1

    def test_connection_errors_are_retried(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("time.sleep", lambda _: None)
        client = FakeBedrockClient(
            errors=[EndpointConnectionError(endpoint_url="https://bedrock")]
        )
        assert len(embedder_with(client, retries=3).embed_documents(["a"])) == 1

    def test_backoff_is_jittered_and_bounded(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Without jitter, concurrent batches retry in lockstep."""
        slept: list[float] = []
        monkeypatch.setattr("time.sleep", slept.append)
        client = FakeBedrockClient(errors=[throttle(), throttle()])
        embedder = BedrockCohereEmbedder(
            IndexConfig(
                embed_dimensions=DIMS,
                embed_max_retries=5,
                embed_base_backoff_seconds=1.0,
                embed_max_backoff_seconds=2.0,
            ),
            AWSConfig(),
        )
        embedder._client = client  # type: ignore[assignment]
        embedder.embed_documents(["a"])

        assert len(slept) == 2
        assert all(0.0 <= delay <= 2.0 for delay in slept)


class TestEmbedderResponseValidation:
    def test_a_short_response_is_an_error(self) -> None:
        """Accepting it would misalign every vector after it with the wrong chunk."""

        class ShortClient(FakeBedrockClient):
            def invoke_model(self, *, modelId: str, body: str) -> dict[str, Any]:  # noqa: N803
                return {"body": FakeBody({"embeddings": [[0.1] * DIMS]})}

        with pytest.raises(EmbeddingError, match="asked for 2 embeddings, got 1"):
            embedder_with(ShortClient()).embed_documents(["a", "b"])

    def test_a_dimension_mismatch_is_an_error(self) -> None:
        with pytest.raises(EmbeddingError, match="EMBED_DIMENSIONS"):
            embedder_with(FakeBedrockClient(dims=8)).embed_documents(["a"])

    def test_an_unexpected_shape_is_an_error(self) -> None:
        class OddClient(FakeBedrockClient):
            def invoke_model(self, *, modelId: str, body: str) -> dict[str, Any]:  # noqa: N803
                return {"body": FakeBody({"nope": []})}

        with pytest.raises(EmbeddingError, match="unexpected embedding response shape"):
            embedder_with(OddClient()).embed_documents(["a"])

    def test_the_cohere_v4_response_shape_is_understood(self) -> None:
        class V4Client(FakeBedrockClient):
            def invoke_model(self, *, modelId: str, body: str) -> dict[str, Any]:  # noqa: N803
                n = len(json.loads(body)["texts"])
                return {"body": FakeBody({"embeddings": {"float": [[0.1] * DIMS] * n}})}

        assert len(embedder_with(V4Client()).embed_documents(["a", "b"])) == 2

    def test_satisfies_the_embedder_protocol(self) -> None:
        assert isinstance(embedder_with(FakeBedrockClient()), Embedder)
        assert isinstance(FakeEmbedder(), Embedder)


# ------------------------------------------------------------- vector store --


class TestLanceDBVectorStore:
    def _store(self, tmp_path: Path) -> LanceDBVectorStore:
        return LanceDBVectorStore(tmp_path / "db", "chunks", DIMS, metric="cosine")

    def test_empty_store(self, tmp_path: Path) -> None:
        store = self._store(tmp_path)
        assert store.count() == 0
        assert store.chunk_ids() == set()

    def test_upsert_then_search(self, tmp_path: Path) -> None:
        store = self._store(tmp_path)
        store.upsert(
            [
                VectorRecord("a", unit([1.0, 0.0, 0.0, 0.0])),
                VectorRecord("b", unit([0.0, 1.0, 0.0, 0.0])),
            ]
        )
        hits = store.search(unit([1.0, 0.0, 0.0, 0.0]), 2)
        assert hits[0].chunk_id == "a"
        assert hits[0].score > hits[1].score

    def test_scores_are_similarities_in_range(self, tmp_path: Path) -> None:
        """Never raw distances -- fusion must not need to know the metric."""
        store = self._store(tmp_path)
        store.upsert(
            [
                VectorRecord("same", unit([1.0, 0.0, 0.0, 0.0])),
                VectorRecord("orthogonal", unit([0.0, 1.0, 0.0, 0.0])),
            ]
        )
        hits = {h.chunk_id: h.score for h in store.search(unit([1.0, 0.0, 0.0, 0.0]), 2)}
        assert hits["same"] == pytest.approx(1.0, abs=1e-4)
        assert hits["orthogonal"] == pytest.approx(0.0, abs=1e-4)

    def test_upsert_replaces_rather_than_duplicating(self, tmp_path: Path) -> None:
        """Re-running a batch after a partial failure must not double rows."""
        store = self._store(tmp_path)
        store.upsert([VectorRecord("a", unit([1.0, 0.0, 0.0, 0.0]))])
        store.upsert([VectorRecord("a", unit([0.0, 1.0, 0.0, 0.0]))])
        assert store.count() == 1

    def test_chunk_ids_reports_what_is_embedded(self, tmp_path: Path) -> None:
        """This is what makes indexing resumable."""
        store = self._store(tmp_path)
        store.upsert([VectorRecord(cid, unit([1.0, 0.0, 0.0, 0.0])) for cid in ("a", "b")])
        assert store.chunk_ids() == {"a", "b"}

    def test_wrong_dimensions_are_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(VectorStoreError, match="dimensional"):
            self._store(tmp_path).upsert([VectorRecord("a", [1.0, 2.0])])

    def test_searching_an_unbuilt_store_says_what_to_run(self, tmp_path: Path) -> None:
        with pytest.raises(VectorStoreError, match="index --dense"):
            self._store(tmp_path).search([1.0, 0.0, 0.0, 0.0], 1)

    def test_drop_empties_the_store(self, tmp_path: Path) -> None:
        store = self._store(tmp_path)
        store.upsert([VectorRecord("a", unit([1.0, 0.0, 0.0, 0.0]))])
        store.drop()
        assert store.count() == 0

    def test_k_of_zero(self, tmp_path: Path) -> None:
        assert self._store(tmp_path).search([1.0, 0.0, 0.0, 0.0], 0) == []

    def test_satisfies_the_vector_store_protocol(self, tmp_path: Path) -> None:
        assert isinstance(self._store(tmp_path), VectorStore)
        assert isinstance(InMemoryVectorStore(), VectorStore)


class TestDenseMeta:
    def _meta(self) -> DenseMeta:
        return DenseMeta(
            schema_version=SCHEMA_VERSION,
            fingerprint="fp",
            model_id="m",
            dimensions=DIMS,
            metric="cosine",
            n_vectors=3,
            built_at="now",
            expected_vectors=3,
            complete=True,
        )

    def test_matches_itself(self) -> None:
        assert self._meta().matches(fingerprint="fp", model_id="m", dimensions=DIMS)

    def test_a_different_corpus_does_not_match(self) -> None:
        assert not self._meta().matches(fingerprint="other", model_id="m", dimensions=DIMS)

    def test_a_different_model_does_not_match(self) -> None:
        """Mixing two models' vectors gives results that look entirely normal."""
        assert not self._meta().matches(fingerprint="fp", model_id="other", dimensions=DIMS)

    def test_a_different_dimensionality_does_not_match(self) -> None:
        assert not self._meta().matches(fingerprint="fp", model_id="m", dimensions=8)

    def test_round_trips_through_disk(self, tmp_path: Path) -> None:
        path = tmp_path / "dense_meta.json"
        written = write_dense_meta(
            path, fingerprint="fp", model_id="m", dimensions=DIMS, metric="cosine", n_vectors=3
        )
        assert read_dense_meta(path) == written

    def test_absent_meta_reads_as_none(self, tmp_path: Path) -> None:
        assert read_dense_meta(tmp_path / "absent.json") is None

    def test_unreadable_meta_reads_as_none(self, tmp_path: Path) -> None:
        path = tmp_path / "dense_meta.json"
        path.write_text("{not json", encoding="utf-8")
        assert read_dense_meta(path) is None


# --------------------------------------------------------- dense retrieval --


def dense_corpus() -> list[Chunk]:
    return [
        make_chunk("mercy", "mercy", play="THE MERCHANT OF VENICE", act="ACT IV"),
        make_chunk("horse", "horse", play="KING RICHARD THE THIRD", act="ACT V"),
        make_chunk("music", "music", play="TWELFTH NIGHT", act="ACT I"),
    ]


def dense_retriever(chunks: list[Chunk] | None = None) -> DenseRetriever:
    chunks = chunks or dense_corpus()
    embedder = FakeEmbedder()
    store = InMemoryVectorStore()
    store.upsert(
        [
            VectorRecord(chunk.chunk_id, embedder.embed_documents([chunk.text])[0])
            for chunk in chunks
        ]
    )
    embedder.document_calls = 0
    return DenseRetriever(embedder, store, chunks)


class TestDenseRetriever:
    def test_finds_the_nearest_chunk(self) -> None:
        assert dense_retriever().search("mercy", k=1)[0].chunk_id == "mercy"

    def test_ranks_are_sequential(self) -> None:
        results = dense_retriever().search("mercy", k=3)
        assert [r.rank for r in results] == [1, 2, 3]

    def test_scores_are_non_increasing(self) -> None:
        results = dense_retriever().search("mercy", k=3)
        assert all(a.score >= b.score for a, b in pairwise(results))

    def test_results_are_labelled_dense(self) -> None:
        assert dense_retriever().search("mercy", k=1)[0].retriever == "dense"

    def test_k_is_respected(self) -> None:
        assert len(dense_retriever().search("mercy", k=2)) == 2

    def test_the_query_is_embedded_as_a_query(self) -> None:
        """The asymmetry that makes or breaks a dense retriever."""
        retriever = dense_retriever()
        retriever.search("mercy", k=1)
        assert retriever._embedder.query_calls == 1  # type: ignore[attr-defined]
        assert retriever._embedder.document_calls == 0  # type: ignore[attr-defined]

    def test_an_empty_query_returns_nothing_and_costs_nothing(self) -> None:
        retriever = dense_retriever()
        assert retriever.search("   ", k=5) == []
        assert retriever._embedder.query_calls == 0  # type: ignore[attr-defined]

    def test_filters_narrow_results(self) -> None:
        results = dense_retriever().search("mercy", k=5, filters={"play": "Richard"})
        assert [r.chunk_id for r in results] == ["horse"]

    def test_a_filter_can_exclude_everything(self) -> None:
        assert dense_retriever().search("mercy", k=5, filters={"play": "Macbeth"}) == []

    def test_ranks_are_renumbered_after_filtering(self) -> None:
        results = dense_retriever().search("mercy", k=5, filters={"act": "V"})
        assert [r.rank for r in results] == list(range(1, len(results) + 1))

    def test_a_vector_with_no_chunk_is_skipped(self) -> None:
        """The two artefacts disagreeing must not silently return a broken result."""
        chunks = dense_corpus()
        embedder = FakeEmbedder()
        store = InMemoryVectorStore()
        store.upsert([VectorRecord("ghost", embedder.embed_documents(["ghost"])[0])])
        store.upsert(
            [
                VectorRecord(c.chunk_id, embedder.embed_documents([c.text])[0])
                for c in chunks
            ]
        )
        results = DenseRetriever(embedder, store, chunks).search("mercy", k=5)
        assert "ghost" not in {r.chunk_id for r in results}


# ------------------------------------------------------- indexing pipeline --


PLAY = """A PLAY
Contents
ACT I
Scene I. A hall
Dramatis Personae
FIRST LORD, a lord

ACT I.
SCENE I. A hall.
Enter First Lord and Second Lord.

FIRST LORD.
The quality of mercy is not strained.

SECOND LORD.
It droppeth as the gentle rain from heaven.

FIRST LORD.
Upon the place beneath.

[Exeunt.]

ACT II.
SCENE I. Another hall.
Enter First Lord.

FIRST LORD.
A horse, a horse, my kingdom for a horse.

SECOND LORD.
None that I would repeat.

FIRST LORD.
Then stay a while.

[Exeunt.]
"""


@pytest.fixture
def dense_config(config: Config, corpus_dir: Path, tmp_path: Path) -> Config:
    from conftest import write_script

    write_script(corpus_dir, "play.txt", PLAY)
    config.index.dir = tmp_path / "index"
    config.index.embed_dimensions = DIMS
    config.chunking = ChunkingConfig()
    return config


class TestDenseIndexing:
    def test_embeds_every_chunk(self, dense_config: Config) -> None:
        embedder, store = FakeEmbedder(), InMemoryVectorStore()
        result = IndexService(dense_config).build(dense=True, embedder=embedder, store=store)

        assert result.dense is not None
        assert result.dense.embedded == result.n_chunks
        assert store.count() == result.n_chunks

    def test_a_second_run_embeds_nothing(self, dense_config: Config) -> None:
        """Re-embedding a corpus that has not changed costs money for nothing."""
        embedder, store = FakeEmbedder(), InMemoryVectorStore()
        IndexService(dense_config).build(dense=True, embedder=embedder, store=store)
        result = IndexService(dense_config).build(dense=True, embedder=embedder, store=store)

        assert result.dense is not None
        assert result.dense.embedded == 0
        assert result.dense.skipped_reason is not None

    def test_only_missing_chunks_are_embedded(self, dense_config: Config) -> None:
        """Resumability: a crash costs the batches in flight, not the corpus."""
        embedder, store = FakeEmbedder(), InMemoryVectorStore()
        first = IndexService(dense_config).build(dense=True, embedder=embedder, store=store)

        # Simulate a crash that lost two chunks' vectors.
        lost = sorted(store.chunk_ids())[:2]
        for chunk_id in lost:
            store._vectors.pop(chunk_id)

        second = IndexService(dense_config).build(dense=True, embedder=embedder, store=store)
        assert second.dense is not None
        assert second.dense.embedded == 2
        assert second.dense.already_embedded == first.n_chunks - 2

    def test_dry_run_sends_nothing(self, dense_config: Config) -> None:
        embedder, store = FakeEmbedder(), InMemoryVectorStore()
        result = IndexService(dense_config).build(
            dense=True, dry_run=True, embedder=embedder, store=store
        )

        assert result.dense is not None
        assert result.dense.dry_run is True
        assert result.dense.embedded == 0
        assert result.dense.estimated_tokens > 0
        assert embedder.document_calls == 0
        assert store.count() == 0

    def test_without_dense_nothing_is_embedded(self, dense_config: Config) -> None:
        """The paid step must never run by accident."""
        embedder, store = FakeEmbedder(), InMemoryVectorStore()
        result = IndexService(dense_config).build(embedder=embedder, store=store)

        assert result.dense is None
        assert embedder.document_calls == 0
        assert store.count() == 0

    def test_a_changed_corpus_drops_the_old_vectors(
        self, dense_config: Config, corpus_dir: Path
    ) -> None:
        """Mixing vectors from two corpora would look entirely normal."""
        from conftest import write_script

        embedder, store = FakeEmbedder(), InMemoryVectorStore()
        IndexService(dense_config).build(dense=True, embedder=embedder, store=store)

        write_script(corpus_dir, "play.txt", PLAY.replace("mercy", "clemency"))
        result = IndexService(dense_config).build(dense=True, embedder=embedder, store=store)

        assert result.dense is not None
        assert result.dense.embedded == result.n_chunks
        assert result.dense.already_embedded == 0

    def test_meta_records_the_model(self, dense_config: Config) -> None:
        embedder, store = FakeEmbedder(), InMemoryVectorStore()
        IndexService(dense_config).build(dense=True, embedder=embedder, store=store)

        meta = read_dense_meta(
            dense_config.index.dir / dense_config.index.dense_meta_filename
        )
        assert meta is not None
        assert meta.model_id == "fake-model"
        assert meta.dimensions == DIMS

    def test_index_metadata_lists_both_indexes(self, dense_config: Config) -> None:
        embedder, store = FakeEmbedder(), InMemoryVectorStore()
        result = IndexService(dense_config).build(dense=True, embedder=embedder, store=store)
        assert result.meta is not None
        assert result.meta.indexes == ["bm25", "dense"]


class ExplodingEmbedder(FakeEmbedder):
    """Embeds a few batches, then fails -- standing in for a crash or a kill."""

    def __init__(self, fail_after_batches: int) -> None:
        super().__init__()
        self.fail_after_batches = fail_after_batches

    def embed_documents(self, texts: Any) -> list[list[float]]:
        if self.document_calls >= self.fail_after_batches:
            msg = "simulated interruption"
            raise EmbeddingError(msg)
        return super().embed_documents(texts)


class TestInterruptedEmbedding:
    """Regression tests for a resumability bug found by an actual interruption.

    The metadata used to be written only after the whole corpus was embedded.
    A run killed part-way therefore left vectors on disk with no record that
    they belonged to this corpus and model -- so the next run treated the index
    as incompatible, dropped every vector already paid for, and started again.
    Resumability that only works when nothing goes wrong is not resumability.
    """

    def _interrupt(self, config: Config, fail_after: int = 1) -> tuple[Any, Any]:
        embedder = ExplodingEmbedder(fail_after_batches=fail_after)
        store = InMemoryVectorStore()
        # One chunk per call, so the failure lands mid-corpus rather than
        # before the first batch or after the last.
        config.index.embed_batch_size = 1
        with pytest.raises(EmbeddingError, match="simulated interruption"):
            IndexService(config).build(dense=True, embedder=embedder, store=store)
        return embedder, store

    def test_vectors_survive_an_interruption(self, dense_config: Config) -> None:
        _, store = self._interrupt(dense_config)
        assert store.count() > 0

    def test_the_index_is_claimed_before_any_spending(self, dense_config: Config) -> None:
        """The marker that makes the next run resume rather than start over."""
        self._interrupt(dense_config)
        meta = read_dense_meta(
            dense_config.index.dir / dense_config.index.dense_meta_filename
        )
        assert meta is not None
        assert meta.model_id == "fake-model"

    def test_an_interrupted_index_is_marked_incomplete(self, dense_config: Config) -> None:
        self._interrupt(dense_config)
        meta = read_dense_meta(
            dense_config.index.dir / dense_config.index.dense_meta_filename
        )
        assert meta is not None
        assert meta.complete is False
        assert meta.expected_vectors > 0

    def test_resuming_embeds_only_the_remainder(self, dense_config: Config) -> None:
        """The whole point: a crash costs the batches in flight, not the corpus."""
        _, store = self._interrupt(dense_config)
        already = store.count()
        assert already > 0

        healthy = FakeEmbedder()
        result = IndexService(dense_config).build(
            dense=True, embedder=healthy, store=store
        )

        assert result.dense is not None
        assert result.dense.already_embedded == already
        assert result.dense.embedded == result.n_chunks - already
        assert store.count() == result.n_chunks

    def test_resuming_does_not_drop_what_was_paid_for(self, dense_config: Config) -> None:
        _, store = self._interrupt(dense_config)
        survivors = set(store.chunk_ids())

        IndexService(dense_config).build(
            dense=True, embedder=FakeEmbedder(), store=store
        )
        assert survivors <= store.chunk_ids()

    def test_a_finished_resume_marks_the_index_complete(self, dense_config: Config) -> None:
        _, store = self._interrupt(dense_config)
        IndexService(dense_config).build(
            dense=True, embedder=FakeEmbedder(), store=store
        )
        meta = read_dense_meta(
            dense_config.index.dir / dense_config.index.dense_meta_filename
        )
        assert meta is not None
        assert meta.complete is True
        assert meta.n_vectors == meta.expected_vectors

    def test_a_fully_embedded_but_unmarked_index_is_finished_not_re_embedded(
        self, dense_config: Config
    ) -> None:
        """Killed after the last batch but before the final write: pay nothing."""
        embedder, store = FakeEmbedder(), InMemoryVectorStore()
        IndexService(dense_config).build(dense=True, embedder=embedder, store=store)

        meta_path = dense_config.index.dir / dense_config.index.dense_meta_filename
        meta = read_dense_meta(meta_path)
        assert meta is not None
        write_dense_meta(
            meta_path,
            fingerprint=meta.fingerprint,
            model_id=meta.model_id,
            dimensions=meta.dimensions,
            metric=meta.metric,
            n_vectors=meta.n_vectors,
            expected_vectors=meta.expected_vectors,
            complete=False,
        )

        fresh = FakeEmbedder()
        result = IndexService(dense_config).build(dense=True, embedder=fresh, store=store)

        assert result.dense is not None
        assert result.dense.embedded == 0
        assert fresh.document_calls == 0
        after = read_dense_meta(meta_path)
        assert after is not None
        assert after.complete is True


class TestIncompleteIndexIsRefused:
    def _half_build(self, config: Config) -> None:
        """Leave a vector index that is valid but only partly populated.

        The model id is aligned with the config so that the *completeness*
        check is what fires, rather than the staleness check catching the
        mismatch first.
        """
        config.index.embed_model_id = "fake-model"
        config.index.embed_batch_size = 1
        with pytest.raises(EmbeddingError):
            IndexService(config).build(
                dense=True,
                embedder=ExplodingEmbedder(fail_after_batches=1),
                store=InMemoryVectorStore(),
            )

    def test_dense_retrieval_refuses_a_half_built_index(self, dense_config: Config) -> None:
        """Retrieving from it would silently omit part of the corpus."""
        self._half_build(dense_config)
        with pytest.raises(VectorStoreError, match="incomplete"):
            DenseRetriever.from_config(dense_config)

    def test_the_error_says_how_to_fix_it(self, dense_config: Config) -> None:
        self._half_build(dense_config)
        with pytest.raises(VectorStoreError, match="index --dense"):
            DenseRetriever.from_config(dense_config)

    def test_a_stale_model_is_refused_too(self, dense_config: Config) -> None:
        """Vectors from a different model would look entirely normal."""
        IndexService(dense_config).build(
            dense=True, embedder=FakeEmbedder(), store=InMemoryVectorStore()
        )
        dense_config.index.embed_model_id = "some-other-model"
        with pytest.raises(VectorStoreError, match="stale"):
            DenseRetriever.from_config(dense_config)


class TestPerTextLengthGuard:
    """Bedrock validates per-text length before the model sees it.

    A chunk over the limit fails the whole batch with a schema error -- after
    the earlier batches have already been paid for. Checking locally means
    --dry-run catches it for free.
    """

    def test_an_over_long_chunk_is_caught_before_spending(
        self, dense_config: Config
    ) -> None:
        dense_config.index.embed_max_chars_per_text = 50
        embedder, store = FakeEmbedder(), InMemoryVectorStore()

        with pytest.raises(ValueError, match="per-text limit"):
            IndexService(dense_config).build(dense=True, embedder=embedder, store=store)
        assert embedder.document_calls == 0

    def test_the_check_is_off_by_default(self, dense_config: Config) -> None:
        assert dense_config.index.embed_max_chars_per_text == 0
        embedder, store = FakeEmbedder(), InMemoryVectorStore()
        result = IndexService(dense_config).build(
            dense=True, embedder=embedder, store=store
        )
        assert result.dense is not None
        assert result.dense.embedded > 0

    def test_dry_run_reports_the_longest_chunk(self, dense_config: Config) -> None:
        result = IndexService(dense_config).build(
            dense=True, dry_run=True, embedder=FakeEmbedder(), store=InMemoryVectorStore()
        )
        assert result.dense is not None
        assert result.dense.longest_chunk_chars > 0
