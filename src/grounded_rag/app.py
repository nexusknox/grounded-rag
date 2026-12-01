"""HTTP API.

/health/live              the process is up (no dependencies checked)
/health/ready             database reachable, pgvector installed, migrations applied;
                          otherwise 503 with the reason
POST   /api/documents     upload a PDF, DOCX or Markdown file (multipart field "file")
GET    /api/documents     list stored documents
DELETE /api/documents/ID  delete a document and everything derived from it
POST   /api/search        retrieve passages: {"question", "k", "mode"}
POST   /api/ask           answer with citations: {"question", "k", "mode"}

The embedding model is loaded once at startup and requests share a connection pool.
Endpoints are plain functions, which FastAPI runs in a thread pool, so a slow embedding
call does not block other requests. The API applies migrations at startup.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Literal

import psycopg
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response, UploadFile
from fastapi.staticfiles import StaticFiles
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, Field

from grounded_rag import __version__
from grounded_rag.answer import Citation, answer_question
from grounded_rag.config import Settings
from grounded_rag.embed import Embedder, make_embedder
from grounded_rag.generate import Generator, OllamaGenerator, answer_with_generator
from grounded_rag.ingest import ingest
from grounded_rag.migrations import MigrationError, load_migrations, migrate, pending
from grounded_rag.parse import MAX_UPLOAD_BYTES, IngestError
from grounded_rag.retrieve import Mode, retrieve
from grounded_rag.store import delete_document, get_document, list_documents

READY_TIMEOUT_SECONDS = 2

Reason = Literal["ok", "database_unreachable", "pgvector_missing", "migrations_pending"]


class Health(BaseModel):
    status: Literal["ok", "unavailable"]
    reason: Reason
    detail: str = ""


def check_ready(database_url: str) -> Health:
    try:
        with psycopg.connect(database_url, connect_timeout=READY_TIMEOUT_SECONDS) as conn:
            installed = conn.execute(
                "SELECT 1 FROM pg_extension WHERE extname = 'vector'"
            ).fetchone()
            if installed is None:
                return Health(status="unavailable", reason="pgvector_missing")
            waiting = pending(conn, load_migrations())
    except psycopg.OperationalError:
        # The driver's message can include the host and user; keep it out of the response.
        return Health(status="unavailable", reason="database_unreachable")
    except MigrationError as exc:
        return Health(status="unavailable", reason="migrations_pending", detail=str(exc))
    if waiting:
        names = ", ".join(m.name for m in waiting)
        return Health(status="unavailable", reason="migrations_pending", detail=names)
    return Health(status="ok", reason="ok")


class Uploaded(BaseModel):
    id: int
    filename: str
    created: bool  # False: the same content was already stored
    chunks: int


class DocumentOut(BaseModel):
    id: int
    filename: str
    title: str
    media_type: str
    chunks: int
    created_at: str


class SearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=5, ge=1, le=20)
    mode: Mode = "hybrid"


class HitOut(BaseModel):
    document_id: int
    position: int
    filename: str
    heading_path: list[str]
    text: str
    page_start: int | None
    page_end: int | None
    score: float
    vector_rank: int | None
    keyword_rank: int | None


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=5, ge=1, le=20)
    mode: Literal["extractive", "llm"] = "extractive"


class CitationOut(BaseModel):
    number: int
    document_id: int
    filename: str
    heading_path: list[str]
    page_start: int | None
    page_end: int | None
    quote: str
    start: int
    end: int


class AnswerOut(BaseModel):
    question: str
    answer: str
    refused: bool
    mode: str
    note: str | None
    best_score: float | None
    citations: list[CitationOut]
    ignored: list[CitationOut]  # passages left out because they looked like instructions


def _citations(items: Sequence[Citation]) -> list[CitationOut]:
    return [
        CitationOut(**{k: v for k, v in asdict(c).items() if k in CitationOut.model_fields})
        for c in items
    ]


def _read_upload(file: UploadFile) -> bytes:
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"the file is over the {MAX_UPLOAD_BYTES // 2**20} MB limit")
    return data


def _connection(request: Request) -> Iterator[psycopg.Connection]:
    with request.app.state.pool.connection() as conn:
        yield conn


def _embedder(request: Request) -> Embedder:
    return request.app.state.embedder  # type: ignore[no-any-return]


def _generator(request: Request) -> Generator | None:
    return request.app.state.generator  # type: ignore[no-any-return]


Conn = Annotated[psycopg.Connection, Depends(_connection)]
Emb = Annotated[Embedder, Depends(_embedder)]
Gen = Annotated[Generator | None, Depends(_generator)]

api = APIRouter(prefix="/api")


@api.post("/documents", response_model=Uploaded, status_code=201)
def upload(file: UploadFile, response: Response, conn: Conn, emb: Emb) -> Uploaded:
    data = _read_upload(file)
    try:
        saved = ingest(conn, file.filename or "upload", data, emb)
    except IngestError as exc:
        raise HTTPException(422, str(exc)) from exc
    if not saved.created:
        response.status_code = 200
    document = get_document(conn, saved.document_id)
    if document is None:  # deleted by another request in the meantime
        raise HTTPException(409, "the document was deleted while it was being uploaded")
    return Uploaded(
        id=document.id, filename=document.filename, created=saved.created, chunks=document.chunks
    )


@api.get("/documents", response_model=list[DocumentOut])
def documents(conn: Conn) -> list[DocumentOut]:
    return [DocumentOut(**asdict(d)) for d in list_documents(conn)]


@api.delete("/documents/{document_id}", status_code=204)
def delete(document_id: int, conn: Conn) -> Response:
    if not delete_document(conn, document_id):
        raise HTTPException(404, "no such document")
    return Response(status_code=204)


@api.post("/search", response_model=list[HitOut])
def search(body: SearchRequest, conn: Conn, emb: Emb) -> list[HitOut]:
    hits = retrieve(conn, emb, body.question, k=body.k, mode=body.mode)
    return [HitOut(**{**asdict(h), "heading_path": list(h.heading_path)}) for h in hits]


@api.post("/ask", response_model=AnswerOut)
def ask(body: AskRequest, conn: Conn, emb: Emb, generator: Gen) -> AnswerOut:
    if body.mode == "llm":
        if generator is None:
            raise HTTPException(400, "LLM mode is not configured; set GENERATOR=ollama")
        answer = answer_with_generator(conn, emb, generator, body.question, k=body.k)
    else:
        answer = answer_question(conn, emb, body.question, k=body.k)
    return AnswerOut(
        question=answer.question,
        answer=answer.text,
        refused=answer.refused,
        mode=answer.mode,
        note=answer.note,
        best_score=answer.best_score,
        citations=_citations(answer.citations),
        ignored=_citations(answer.ignored),
    )


def create_app(
    settings: Settings | None = None,
    *,
    embedder: Embedder | None = None,
    generator: Generator | None = None,
) -> FastAPI:
    """`embedder` and `generator` override the ones named in settings (tests use this)."""
    settings = settings or Settings.from_env()
    if generator is None and settings.generator == "ollama":
        generator = OllamaGenerator(settings.ollama_model, settings.ollama_url)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        migrate(settings.database_url)
        app.state.embedder = embedder or make_embedder(settings.embedder)
        app.state.generator = generator
        with ConnectionPool(
            settings.database_url, min_size=1, max_size=10, kwargs={"autocommit": True}
        ) as pool:
            app.state.pool = pool
            yield

    app = FastAPI(title="grounded-rag", version=__version__, lifespan=lifespan)
    app.include_router(api)

    @app.get("/health/live")
    def live() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/health/ready", response_model=Health)
    def ready(response: Response) -> Health:
        health = check_ready(settings.database_url)
        if health.status != "ok":
            response.status_code = 503
        return health

    if settings.ui_dir:
        ui = Path(settings.ui_dir)
        if not (ui / "index.html").is_file():
            raise FileNotFoundError(f"UI_DIR has no index.html: {ui}")
        # Mounted last, so the API routes above take precedence over static files.
        app.mount("/", StaticFiles(directory=ui, html=True), name="ui")

    return app
