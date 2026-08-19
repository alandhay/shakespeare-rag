"""Tests for the reranker and the retriever that wraps one.

**No network.** Bedrock is stubbed with a fake client injected into the
reranker, so batching, retry, response validation and the reordering logic are
all exercised without a call leaving the machine or costing anything.
"""

from __future__ import annotations

import json
from itertools import pairwise
from typing import Any

import pytest
from botocore.exceptions import ClientError, EndpointConnectionError

from conftest import make_chunk
from scriptrag.config import AWSConfig, Config, RetrievalConfig
from scriptrag.models import Chunk
from scriptrag.retrieve.base import Result
from scriptrag.retrieve.registry import build_retrievers
from scriptrag.retrieve.rerank import (
    BedrockCohereReranker,
    RerankedRetriever,
    Reranker,
    RerankError,
)


class FakeBody:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def read(self) -> bytes:
        return json.dumps(self._payload).encode()


class FakeRerankClient:
    """Scores documents by how early a marker word appears in them."""

    def __init__(
        self, scores: list[float] | None = None, errors: list[Exception] | None = None
    ) -> None:
        self.scores = scores
        self.errors = list(errors or [])
        self.requests: list[dict[str, Any]] = []

    def invoke_model(self, *, modelId: str, body: str) -> dict[str, Any]:  # noqa: N803
        payload = json.loads(body)
        self.requests.append({"modelId": modelId, **payload})
        if self.errors:
            raise self.errors.pop(0)
        n = len(payload["documents"])
        scores = self.scores if self.scores is not None else [1.0 / (i + 1) for i in range(n)]
        return {
            "body": FakeBody(
                {"results": [{"index": i, "relevance_score": s} for i, s in enumerate(scores[:n])]}
            )
        }


def throttle() -> ClientError:
    return ClientError(
        {"Error": {"Code": "ThrottlingException", "Message": "slow down"}}, "InvokeModel"
    )


def denied() -> ClientError:
    return ClientError(
        {"Error": {"Code": "AccessDeniedException", "Message": "no"}}, "InvokeModel"
    )


def reranker_with(client: FakeRerankClient, **overrides: Any) -> BedrockCohereReranker:
    config = RetrievalConfig(
        rerank_max_retries=overrides.pop("retries", 3),
        rerank_base_backoff_seconds=0.0,
        rerank_max_backoff_seconds=0.0,
        **overrides,
    )
    reranker = BedrockCohereReranker(config, AWSConfig())
    reranker._client = client  # type: ignore[assignment]
    return reranker


class ScriptedReranker:
    """Returns a fixed ordering, so the wrapper can be tested in isolation."""

    model_id = "fake-reranker"

    def __init__(self, scores_by_text: dict[str, float]) -> None:
        self.scores_by_text = scores_by_text
        self.calls = 0
        self.last_documents: list[str] = []

    def rerank(self, query: str, documents: Any) -> list[tuple[int, float]]:
        self.calls += 1
        self.last_documents = list(documents)
        return [
            (index, self.scores_by_text.get(text, 0.0))
            for index, text in enumerate(documents)
        ]


class ScriptedArm:
    """A retriever returning a fixed ranking."""

    def __init__(self, name: str, chunks: list[Chunk]) -> None:
        self._name = name
        self._chunks = chunks
        self.last_k: int | None = None
        self.last_filters: dict[str, Any] | None = None

    @property
    def name(self) -> str:
        return self._name

    def search(
        self, query: str, k: int = 10, filters: dict[str, Any] | None = None
    ) -> list[Result]:
        self.last_k = k
        self.last_filters = filters
        return [
            Result(chunk=chunk, score=1.0 / rank, rank=rank, retriever=self._name)
            for rank, chunk in enumerate(self._chunks[:k], start=1)
        ]


# ---------------------------------------------------------------- reranker --


class TestBedrockCohereReranker:
    def test_returns_index_score_pairs(self) -> None:
        pairs = reranker_with(FakeRerankClient()).rerank("q", ["a", "b", "c"])
        assert [i for i, _ in pairs] == [0, 1, 2]
        assert all(0.0 <= s <= 1.0 for _, s in pairs)

    def test_sends_the_api_version_bedrock_requires(self) -> None:
        """Omitting it is rejected as a malformed body."""
        client = FakeRerankClient()
        reranker_with(client).rerank("q", ["a"])
        assert client.requests[0]["api_version"] == 2

    def test_sends_the_query_and_documents(self) -> None:
        client = FakeRerankClient()
        reranker_with(client).rerank("mercy", ["one", "two"])
        assert client.requests[0]["query"] == "mercy"
        assert client.requests[0]["documents"] == ["one", "two"]

    def test_asks_for_every_document_back(self) -> None:
        """The wrapper does the truncation, so nothing is silently dropped."""
        client = FakeRerankClient()
        reranker_with(client).rerank("q", ["a", "b", "c"])
        assert client.requests[0]["top_n"] == 3

    def test_no_documents_makes_no_call(self) -> None:
        client = FakeRerankClient()
        assert reranker_with(client).rerank("q", []) == []
        assert client.requests == []

    def test_counts_calls(self) -> None:
        reranker = reranker_with(FakeRerankClient())
        reranker.rerank("q", ["a"])
        reranker.rerank("q", ["b"])
        assert reranker.calls == 2

    def test_satisfies_the_reranker_protocol(self) -> None:
        assert isinstance(reranker_with(FakeRerankClient()), Reranker)
        assert isinstance(ScriptedReranker({}), Reranker)


class TestRerankerRetries:
    def test_retries_a_throttle(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("time.sleep", lambda _: None)
        client = FakeRerankClient(errors=[throttle(), throttle()])
        assert len(reranker_with(client, retries=5).rerank("q", ["a"])) == 1

    def test_gives_up_after_the_budget(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("time.sleep", lambda _: None)
        client = FakeRerankClient(errors=[throttle()] * 5)
        with pytest.raises(RerankError, match="after 3 attempts"):
            reranker_with(client, retries=3).rerank("q", ["a"])

    def test_a_non_retryable_error_fails_at_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("time.sleep", lambda _: None)
        client = FakeRerankClient(errors=[denied()])
        with pytest.raises(RerankError, match="AccessDeniedException"):
            reranker_with(client, retries=5).rerank("q", ["a"])
        assert len(client.requests) == 1

    def test_connection_errors_are_retried(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("time.sleep", lambda _: None)
        client = FakeRerankClient(errors=[EndpointConnectionError(endpoint_url="https://x")])
        assert len(reranker_with(client, retries=3).rerank("q", ["a"])) == 1


class TestRerankerResponseValidation:
    def test_an_unexpected_shape_is_an_error(self) -> None:
        class OddClient(FakeRerankClient):
            def invoke_model(self, *, modelId: str, body: str) -> dict[str, Any]:  # noqa: N803
                return {"body": FakeBody({"nope": []})}

        with pytest.raises(RerankError, match="unexpected rerank response shape"):
            reranker_with(OddClient()).rerank("q", ["a"])

    def test_an_out_of_range_index_is_an_error(self) -> None:
        """It would attach a score to the wrong chunk, invisibly."""

        class BadIndexClient(FakeRerankClient):
            def invoke_model(self, *, modelId: str, body: str) -> dict[str, Any]:  # noqa: N803
                return {"body": FakeBody({"results": [{"index": 9, "relevance_score": 0.5}]})}

        with pytest.raises(RerankError, match="index 9 for 2 documents"):
            reranker_with(BadIndexClient()).rerank("q", ["a", "b"])


# -------------------------------------------------------- wrapped retriever --


def corpus() -> list[Chunk]:
    return [make_chunk(f"c{i}", f"text {i}") for i in range(1, 6)]


class TestRerankedRetriever:
    def _wrapped(
        self, scores: dict[str, float] | None = None, **kwargs: Any
    ) -> tuple[RerankedRetriever, ScriptedArm, ScriptedReranker]:
        chunks = corpus()
        arm = ScriptedArm("inner", chunks)
        reranker = ScriptedReranker(
            scores if scores is not None else {c.text: 1.0 / (i + 1) for i, c in enumerate(chunks)}
        )
        return RerankedRetriever(arm, reranker, **kwargs), arm, reranker

    def test_reorders_by_rerank_score(self) -> None:
        """The retriever's last candidate becomes first when scored highest."""
        scores = {"text 1": 0.1, "text 2": 0.2, "text 3": 0.3, "text 4": 0.4, "text 5": 0.9}
        wrapped, _, _ = self._wrapped(scores)
        assert [r.chunk_id for r in wrapped.search("q", k=5)] == [
            "c5", "c4", "c3", "c2", "c1",
        ]

    def test_the_score_is_the_reranker_score(self) -> None:
        """Not the retriever's -- a BM25 18 and a rerank 0.9 mean different things."""
        wrapped, _, _ = self._wrapped({"text 3": 0.77})
        top = wrapped.search("q", k=1)[0]
        assert top.chunk_id == "c3"
        assert top.score == pytest.approx(0.77)

    def test_ranks_are_sequential(self) -> None:
        wrapped, _, _ = self._wrapped()
        assert [r.rank for r in wrapped.search("q", k=3)] == [1, 2, 3]

    def test_scores_are_non_increasing(self) -> None:
        wrapped, _, _ = self._wrapped()
        results = wrapped.search("q", k=5)
        assert all(a.score >= b.score for a, b in pairwise(results))

    def test_k_is_respected(self) -> None:
        wrapped, _, _ = self._wrapped()
        assert len(wrapped.search("q", k=2)) == 2

    def test_the_pool_is_deeper_than_k(self) -> None:
        """Reranking ten candidates can only reorder ten."""
        wrapped, arm, _ = self._wrapped(top_n=50)
        wrapped.search("q", k=3)
        assert arm.last_k == 50

    def test_pool_depth_never_falls_below_k(self) -> None:
        wrapped, arm, _ = self._wrapped(top_n=2)
        wrapped.search("q", k=25)
        assert arm.last_k == 25

    def test_filters_reach_the_inner_retriever(self) -> None:
        wrapped, arm, _ = self._wrapped()
        wrapped.search("q", k=3, filters={"play": "HAMLET"})
        assert arm.last_filters == {"play": "HAMLET"}

    def test_the_reranker_sees_chunk_text_verbatim(self) -> None:
        """No metadata prefix: it would judge text the index never contained."""
        wrapped, _, reranker = self._wrapped()
        wrapped.search("q", k=3)
        assert reranker.last_documents == [f"text {i}" for i in range(1, 6)]

    def test_results_record_the_pre_rerank_rank(self) -> None:
        """So the report can show what the reranker actually changed."""
        wrapped, _, _ = self._wrapped({"text 5": 0.9})
        top = wrapped.search("q", k=1)[0]
        assert top.component_ranks == (("inner", 5),)

    def test_an_empty_pool_costs_nothing(self) -> None:
        chunks: list[Chunk] = []
        reranker = ScriptedReranker({})
        wrapped = RerankedRetriever(ScriptedArm("inner", chunks), reranker)
        assert wrapped.search("q", k=5) == []
        assert reranker.calls == 0

    def test_ties_break_on_chunk_id(self) -> None:
        wrapped, _, _ = self._wrapped(dict.fromkeys([f"text {i}" for i in range(1, 6)], 0.5))
        first = [r.chunk_id for r in wrapped.search("q", k=5)]
        second = [r.chunk_id for r in wrapped.search("q", k=5)]
        assert first == second == ["c1", "c2", "c3", "c4", "c5"]

    def test_the_name_records_what_was_wrapped(self) -> None:
        wrapped, _, _ = self._wrapped()
        assert wrapped.name == "reranked-inner"

    def test_the_name_can_be_overridden(self) -> None:
        wrapped, _, _ = self._wrapped(name="reranked")
        assert wrapped.name == "reranked"

    def test_satisfies_the_retriever_protocol(self) -> None:
        from scriptrag.retrieve import Retriever

        wrapped, _, _ = self._wrapped()
        assert isinstance(wrapped, Retriever)


class TestRerankRegistry:
    def test_reranked_wraps_the_configured_arm(self) -> None:
        assert Config().retrieval.rerank_wraps == "hybrid"

    def test_an_unwrappable_name_is_rejected(self) -> None:
        from scriptrag.retrieve import UnknownRetrieverError

        with pytest.raises(UnknownRetrieverError, match="cannot rerank"):
            build_retrievers(Config(), ["reranked-nope"])
