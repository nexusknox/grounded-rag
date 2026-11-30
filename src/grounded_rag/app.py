"""HTTP API.

/health/live  - the process is up (no dependencies checked).
/health/ready - the database is reachable, pgvector is installed and every migration
                is applied; otherwise 503 with the reason, so an orchestrator holds
                traffic back and an operator can see what is wrong.
"""

from __future__ import annotations

from typing import Literal

import psycopg
from fastapi import FastAPI, Response
from pydantic import BaseModel

from grounded_rag import __version__
from grounded_rag.config import Settings
from grounded_rag.migrations import MigrationError, load_migrations, pending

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


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    app = FastAPI(title="grounded-rag", version=__version__)

    @app.get("/health/live")
    def live() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/health/ready", response_model=Health)
    def ready(response: Response) -> Health:
        health = check_ready(settings.database_url)
        if health.status != "ok":
            response.status_code = 503
        return health

    return app
