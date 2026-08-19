"""The HTTP layer: a thin shell around :class:`~scriptrag.serve.service.AskService`.

Deliberately thin. Everything interesting -- retrieval, passage reassembly,
attribution -- happens in modules that are testable without a server, and this
file only turns dataclasses into JSON and errors into status codes. That split is
what lets the whole answering path be tested with no HTTP client at all.

The service is built once at start-up rather than per request, because reading
2,067 chunks and re-ingesting the corpus takes seconds and answering takes
milliseconds. A start-up failure is deliberately fatal: a server that accepts
requests it cannot answer is worse than one that refuses to boot and says why.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from scriptrag.config import Config, get_config
from scriptrag.index.store import IndexNotBuiltError
from scriptrag.logging import configure_logging, get_logger
from scriptrag.passage import Passage
from scriptrag.retrieve.base import FilterError
from scriptrag.serve.service import Answer, AskService, Candidate, NotAnsweredError

log = get_logger(__name__)

#: The single-page front end, served from the repository rather than packaged,
#: so it can be edited without reinstalling anything.
WEB_ROOT = Path(__file__).resolve().parents[3] / "web"


class AskRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    #: Override the configuration. Omitted, the best available one is used.
    configuration: str | None = None
    alternatives: int = Field(default=4, ge=0, le=10)
    filters: dict[str, Any] | None = None


def _passage_json(passage: Passage) -> dict[str, Any]:
    return {
        "passage_id": passage.passage_id,
        "kind": str(passage.kind),
        "citation": passage.citation,
        "work": passage.work,
        "work_kind": passage.work_kind,
        "act": passage.act,
        "scene": passage.scene,
        "location": passage.location,
        "label": passage.label,
        "characters": list(passage.characters),
        "text": passage.text,
        "complete": passage.complete,
        "line_count": passage.line_count,
        "char_start": passage.char_start,
        "char_end": passage.char_end,
        "chunk_ids": list(passage.chunk_ids),
        "ordinal": passage.ordinal,
        "sibling_count": passage.sibling_count,
    }


def _candidate_json(candidate: Candidate) -> dict[str, Any]:
    return {
        "chunk_id": candidate.chunk_id,
        "score": round(candidate.score, 4),
        "rank": candidate.rank,
        "found_by": [{"arm": arm, "rank": rank} for arm, rank in candidate.found_by],
        "passage": _passage_json(candidate.passage),
    }


def _answer_json(answer: Answer) -> dict[str, Any]:
    return {
        "query": answer.query,
        "reading": {
            "kind": str(answer.reading.kind),
            "confidence": answer.reading.confidence,
            "reasons": list(answer.reading.reasons),
            "explanation": answer.reading.explanation,
        },
        "configuration": answer.configuration,
        "elapsed_ms": answer.elapsed_ms,
        "answer": _candidate_json(answer.best),
        "alternatives": [_candidate_json(c) for c in answer.alternatives],
        "context": {
            "previous": _passage_json(answer.previous) if answer.previous else None,
            "next": _passage_json(answer.next) if answer.next else None,
        },
    }


def create_app(config: Config | None = None, *, service: AskService | None = None) -> FastAPI:
    """Build the application.

    ``service`` is injectable so tests can supply one built over a small fixture
    corpus instead of standing up the real index.
    """
    resolved = config or get_config()
    state: dict[str, AskService] = {}
    if service is not None:
        state["service"] = service

    def ask_service() -> AskService:
        if "service" not in state:
            state["service"] = AskService(resolved)
        return state["service"]

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        # Fail loudly at boot rather than on the first reader's question: a
        # server that accepts requests it cannot answer is worse than one that
        # refuses to start and says why.
        ask_service()
        yield

    app = FastAPI(
        lifespan=lifespan,
        title="scriptrag",
        summary="Find the scene, sonnet or poem you are thinking of, in full, with attribution.",
        version="0.1.0",
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
    )

    @app.exception_handler(NotAnsweredError)
    def _not_answered(_: Any, exc: NotAnsweredError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        svc = ask_service()
        return {
            "status": "ok",
            "chunks": svc.chunk_count,
            "works": len(svc.works),
            "fingerprint": svc.fingerprint,
            "configurations": svc.configurations,
            "default_configuration": svc.default_configuration(),
            "unavailable": svc.unavailable,
        }

    @app.get("/api/works")
    def works() -> dict[str, Any]:
        return {"works": ask_service().works}

    @app.post("/api/ask")
    def ask(request: AskRequest) -> dict[str, Any]:
        try:
            answer = ask_service().ask(
                request.query,
                configuration=request.configuration,
                alternatives=request.alternatives,
                filters=request.filters,
            )
        except NotAnsweredError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except FilterError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except IndexNotBuiltError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return _answer_json(answer)

    @app.get("/api/passage/{chunk_id}")
    def passage(chunk_id: str, query: str = "") -> dict[str, Any]:
        try:
            found = ask_service().passage(chunk_id, query=query)
        except NotAnsweredError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return _passage_json(found)

    if WEB_ROOT.is_dir():
        app.mount("/static", StaticFiles(directory=WEB_ROOT), name="static")

        @app.get("/", include_in_schema=False)
        def index() -> FileResponse:
            return FileResponse(WEB_ROOT / "index.html")
    else:  # pragma: no cover - only when the package is installed without web/
        log.warning("serve.no_web_root", path=str(WEB_ROOT))

    return app


def run(host: str, port: int, *, reload: bool = False) -> None:
    """Start the server. Imported lazily so uvicorn is only needed to serve."""
    import uvicorn

    configure_logging(get_config().logging)
    uvicorn.run(
        "scriptrag.serve.app:application" if reload else create_app(),
        host=host,
        port=port,
        reload=reload,
        log_config=None,
    )


#: Module-level app for `uvicorn scriptrag.serve.app:application --reload`.
def __getattr__(name: str) -> Any:  # pragma: no cover - import-time convenience
    if name == "application":
        return create_app()
    raise AttributeError(name)
