"""Test database setup.

Tests need a PostgreSQL server with pgvector, given as DATABASE_URL (CI starts one as a
service; locally, `docker compose up -d db`). Each test gets its own new database,
dropped afterwards, so tests never see each other's data.

Tests marked `model` download and run the real embedding model. They run only when
GROUNDED_RAG_MODEL_TESTS=1. CI sets it, so there they cannot be skipped silently: if the
model cannot be downloaded, they fail.
"""

import os
import uuid
from collections.abc import Iterator
from urllib.parse import urlsplit, urlunsplit

import psycopg
import pytest
from psycopg import sql

from grounded_rag.embed import HashingEmbedder


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    if os.environ.get("GROUNDED_RAG_MODEL_TESTS") == "1":
        return
    skip = pytest.mark.skip(reason="needs the embedding model; set GROUNDED_RAG_MODEL_TESTS=1")
    for item in items:
        if "model" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def embedder() -> HashingEmbedder:
    """Word-hashing vectors: deterministic and offline. Not semantic; see embed.py."""
    return HashingEmbedder()


def _server_url() -> str:
    url = os.environ.get("DATABASE_URL")
    if not url:
        pytest.exit("DATABASE_URL is not set; see the README's Development section", 2)
    return url


def _with_database(url: str, name: str) -> str:
    parts = urlsplit(url)
    return urlunsplit(parts._replace(path=f"/{name}"))


@pytest.fixture
def database_url() -> Iterator[str]:
    """A fresh, empty database on the test server; dropped after the test."""
    server = _server_url()
    name = f"test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(server, autocommit=True) as conn:
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    try:
        yield _with_database(server, name)
    finally:
        with psycopg.connect(server, autocommit=True) as conn:
            conn.execute(
                sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name))
            )
