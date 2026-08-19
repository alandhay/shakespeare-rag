"""Tests for the chat front end's answering path.

Two things are worth pinning here and neither is about HTTP.

**The reading is shown, not obeyed.** A misread question must still be answered
by the best-measured configuration, because routing by query type measured
*worse* than not routing. A test that let the reading pick the retriever would
quietly re-introduce the mistake this project recorded in its engineering log.

**The answer is verbatim.** Nothing in this path may generate, summarise or
repair text. The assertion that the returned passage is a slice of the corpus is
the one that matters most; everything else is presentation.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient

from scriptrag.index.store import IndexMeta
from scriptrag.models import Chunk, RawDocument
from scriptrag.passage import PassageAssembler
from scriptrag.retrieve.base import Result
from scriptrag.serve.app import create_app
from scriptrag.serve.reading import QueryReading, read_query
from scriptrag.serve.service import Answer, AskService, Candidate, NotAnsweredError

TEXT = (
    "SCENE I. Venice. A court of justice.\n\n"
    "PORTIA.\n"
    "The quality of mercy is not strain'd,\n"
    "It droppeth as the gentle rain from heaven.\n\n"
    "SHYLOCK.\n"
    "On what compulsion must I?\n"
)


# ------------------------------------------------------------------ reading --


class TestReading:
    @pytest.mark.parametrize(
        "query",
        [
            "the line about the quality of mercy",
            'the bit that goes "we are such stuff as dreams"',
            "Shall I compare thee to a summer's day",
            "To be, or not to be",
        ],
    )
    def test_lexical(self, query: str) -> None:
        assert read_query(query).kind is QueryReading.LEXICAL

    @pytest.mark.parametrize(
        "query",
        [
            "the scene where the two brothers argue about the inheritance",
            "a king divides his kingdom between his daughters and regrets it",
            "when a general is persuaded by his wife to murder the king in his sleep",
        ],
    )
    def test_semantic(self, query: str) -> None:
        assert read_query(query).kind is QueryReading.SEMANTIC

    def test_archaic_english_reads_as_a_quotation(self) -> None:
        """Nobody paraphrases a scene in second-person singular."""
        reading = read_query("wherefore art thou")
        assert reading.kind is QueryReading.LEXICAL
        assert any("own English" in reason for reason in reading.reasons)

    def test_every_reading_carries_its_evidence(self) -> None:
        """A classification with no stated reason cannot be argued with."""
        assert read_query("the scene where a ghost appears on the battlements").reasons

    def test_a_bare_name_reads_as_a_fragment_someone_remembers(self) -> None:
        assert read_query("Verona").kind is QueryReading.LEXICAL

    def test_an_undecidable_query_defaults_to_semantic_and_says_so(self) -> None:
        """No signal either way. Semantic is the safer default -- a description
        searched as a quotation finds nothing, but the reranker reads the words
        of a quotation either way."""
        # Eleven words: too many to read as a fragment, too few to read as
        # a description. Neither branch fires, which is the tie this pins.
        reading = read_query("a room in the palace at night with candles and music")
        assert reading.kind is QueryReading.SEMANTIC
        assert reading.confidence < 0.5

    def test_the_explanation_is_a_sentence(self) -> None:
        assert read_query("the line about mercy").explanation.endswith(".")


# ------------------------------------------------------------------ service --


def _document() -> RawDocument:
    return RawDocument(
        doc_id="mv",
        key="mv.txt",
        uri="file://mv.txt",
        text=TEXT,
        title="THE MERCHANT OF VENICE",
        work_kind="play",
        byte_size=len(TEXT),
        encoding="utf-8",
        text_sha256=hashlib.sha256(TEXT.encode()).hexdigest(),
        fetched_at=datetime.now(UTC),
    )


def _chunks() -> list[Chunk]:
    pieces = [
        (
            "mv-1",
            "SCENE I. Venice. A court of justice.\n\nPORTIA.\nThe quality of mercy"
            " is not strain'd,\nIt droppeth as the gentle rain from heaven.",
        ),
        ("mv-2", "SHYLOCK.\nOn what compulsion must I?"),
    ]
    chunks = []
    for chunk_id, body in pieces:
        start = TEXT.index(body)
        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                doc_id="mv",
                play="THE MERCHANT OF VENICE",
                work_kind="play",
                kind="scene",
                text=body,
                char_start=start,
                char_end=start + len(body),
                act="ACT IV",
                scene="SCENE I",
                location="Venice. A court of justice.",
                characters_present=("PORTIA",) if chunk_id == "mv-1" else ("SHYLOCK",),
                token_estimate=40,
            )
        )
    return chunks


class StubRetriever:
    """Returns a fixed ranking, so the tests measure assembly rather than search."""

    def __init__(self, name: str = "reranked", order: tuple[str, ...] = ("mv-1", "mv-2")) -> None:
        self._name = name
        self._order = order
        self.calls: list[tuple[str, int]] = []

    @property
    def name(self) -> str:
        return self._name

    def search(
        self, query: str, k: int = 10, filters: dict[str, Any] | None = None
    ) -> list[Result]:
        self.calls.append((query, k))
        lookup = {chunk.chunk_id: chunk for chunk in _chunks()}
        return [
            Result(
                chunk=lookup[chunk_id],
                score=1.0 - index / 10,
                rank=index + 1,
                retriever=self._name,
                component_ranks=(("bm25", index + 1), ("dense", index + 2)),
            )
            for index, chunk_id in enumerate(self._order[:k])
        ]


def _service(retrievers: dict[str, Any] | None = None) -> AskService:
    """An AskService assembled directly, bypassing disk and AWS entirely."""
    service = AskService.__new__(AskService)
    chunks = _chunks()
    service._chunks = chunks
    service._assembler = PassageAssembler(chunks, [_document()])
    service._retrievers = retrievers or {"reranked": StubRetriever()}
    service._unavailable = {}
    service._works = ["THE MERCHANT OF VENICE"]

    service._meta = IndexMeta(
        schema_version=1,
        fingerprint="testfingerprint",
        n_chunks=len(chunks),
        built_at="2026-01-01T00:00:00Z",
        chunking={},
        indexes=["bm25"],
    )
    return service


class TestAskService:
    def test_the_answer_is_the_whole_scene_not_the_chunk(self) -> None:
        answer = _service().ask("the quality of mercy")
        assert answer.best.passage.chunk_ids == ("mv-1", "mv-2")
        assert "On what compulsion" in answer.best.passage.text

    def test_the_answer_is_verbatim_corpus_text(self) -> None:
        """The one assertion that must never be relaxed."""
        answer = _service().ask("the quality of mercy")
        assert answer.best.passage.text in TEXT

    def test_attribution(self) -> None:
        passage = _service().ask("mercy").best.passage
        assert passage.citation == "The Merchant of Venice, Act IV, Scene I"
        assert passage.location == "Venice. A court of justice."
        assert set(passage.characters) == {"PORTIA", "SHYLOCK"}

    def test_parts_of_one_scene_collapse_to_one_answer(self) -> None:
        """Two chunks of the same scene are one result, not two."""
        answer = _service().ask("mercy")
        assert answer.alternatives == ()

    def test_a_misread_query_still_uses_the_best_configuration(self) -> None:
        """Reading drives explanation only -- routing by type measured worse."""
        service = _service()
        answer = service.ask("Verona")
        assert answer.configuration == "reranked"

    def test_the_reading_is_reported(self) -> None:
        answer = _service().ask("the line about the quality of mercy")
        assert answer.reading.kind is QueryReading.LEXICAL
        assert answer.reading.reasons

    def test_component_ranks_are_carried_through(self) -> None:
        assert _service().ask("mercy").best.found_by == (("bm25", 1), ("dense", 2))

    def test_an_empty_question_is_refused(self) -> None:
        with pytest.raises(NotAnsweredError, match="ask me about"):
            _service().ask("   ")

    def test_an_unknown_configuration_is_refused_by_name(self) -> None:
        with pytest.raises(NotAnsweredError, match="not available"):
            _service().ask("mercy", configuration="magic")

    def test_the_best_available_configuration_is_preferred(self) -> None:
        service = _service({"bm25": StubRetriever("bm25"), "hybrid": StubRetriever("hybrid")})
        assert service.default_configuration() == "hybrid"

    def test_it_falls_back_when_the_dense_index_is_absent(self) -> None:
        service = _service({"bm25": StubRetriever("bm25")})
        assert service.ask("mercy").configuration == "bm25"

    def test_more_alternatives_are_requested_than_returned(self) -> None:
        """Deduplication happens after retrieval, so the fetch must over-ask."""
        retriever = StubRetriever()
        service = _service({"reranked": retriever})
        service.ask("mercy", alternatives=4)
        assert retriever.calls[0][1] == 5


# ---------------------------------------------------------------------- api --


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app(service=_service()))


class TestApi:
    def test_health(self, client: TestClient) -> None:
        body = client.get("/api/health").json()
        assert body["status"] == "ok"
        assert body["chunks"] == 2
        assert body["default_configuration"] == "reranked"

    def test_ask(self, client: TestClient) -> None:
        response = client.post("/api/ask", json={"query": "the quality of mercy"})
        assert response.status_code == 200
        body = response.json()
        assert body["answer"]["passage"]["citation"] == ("The Merchant of Venice, Act IV, Scene I")
        assert body["reading"]["kind"] in {"lexical", "semantic"}
        assert body["configuration"] == "reranked"

    def test_the_served_text_is_verbatim(self, client: TestClient) -> None:
        body = client.post("/api/ask", json={"query": "mercy"}).json()
        assert body["answer"]["passage"]["text"] in TEXT

    def test_an_empty_query_is_a_client_error(self, client: TestClient) -> None:
        assert client.post("/api/ask", json={"query": ""}).status_code == 422

    def test_an_unknown_configuration_explains_itself(self, client: TestClient) -> None:
        response = client.post("/api/ask", json={"query": "mercy", "configuration": "magic"})
        assert response.status_code == 422
        assert "reranked" in response.json()["detail"]

    def test_a_passage_can_be_fetched_by_chunk(self, client: TestClient) -> None:
        body = client.get("/api/passage/mv-2").json()
        assert body["citation"] == "The Merchant of Venice, Act IV, Scene I"

    def test_an_unknown_chunk_is_a_404(self, client: TestClient) -> None:
        assert client.get("/api/passage/nope").status_code == 404

    def test_works(self, client: TestClient) -> None:
        assert client.get("/api/works").json()["works"] == ["THE MERCHANT OF VENICE"]

    def test_the_front_end_is_served(self, client: TestClient) -> None:
        response = client.get("/")
        assert response.status_code == 200
        assert "which scene" in response.text.casefold()


def test_answer_dataclasses_are_immutable() -> None:
    """Answers are records of what happened; nothing should edit one after the fact."""
    answer: Answer = _service().ask("mercy")
    candidate: Candidate = answer.best
    with pytest.raises(AttributeError):
        candidate.score = 2.0  # type: ignore[misc]
