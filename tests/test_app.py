"""Settings and health endpoints."""

import re

import psycopg
import pytest
from fastapi.testclient import TestClient

import grounded_rag
from grounded_rag.app import create_app
from grounded_rag.config import ConfigError, Settings
from grounded_rag.migrations import migrate


def client(url: str) -> TestClient:
    return TestClient(create_app(Settings(database_url=url)))


def test_version_comes_from_the_installed_package() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+", grounded_rag.__version__)


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({}, "DATABASE_URL is not set"),
        ({"DATABASE_URL": "  "}, "DATABASE_URL is not set"),
        ({"DATABASE_URL": "mysql://x"}, "must be a postgresql:// URL"),
    ],
)
def test_missing_or_wrong_settings_fail_at_startup(env: dict[str, str], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        Settings.from_env(env)


def test_live_needs_no_database() -> None:
    response = client("postgresql://nobody@127.0.0.1:1/none").get("/health/live")
    assert (response.status_code, response.json()) == (200, {"status": "ok"})


def test_ready_after_migrating(database_url: str) -> None:
    migrate(database_url)
    response = client(database_url).get("/health/ready")
    assert (response.status_code, response.json()["reason"]) == (200, "ok")


def test_not_ready_before_migrating(database_url: str) -> None:
    response = client(database_url).get("/health/ready")
    assert response.status_code == 503
    # pgvector is not installed yet either; that is reported first.
    assert response.json()["reason"] == "pgvector_missing"


def test_not_ready_with_pending_migrations(database_url: str) -> None:
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute("CREATE EXTENSION vector")
    body = client(database_url).get("/health/ready").json()
    assert body["reason"] == "migrations_pending"
    assert body["detail"].startswith("0001_enable_pgvector.sql")


def test_unreachable_database_does_not_leak_connection_details() -> None:
    response = client("postgresql://secretuser:hunter2@127.0.0.1:1/db").get("/health/ready")
    assert response.status_code == 503
    assert response.json() == {
        "status": "unavailable",
        "reason": "database_unreachable",
        "detail": "",
    }


def test_embedder_defaults_to_the_local_model_and_is_validated() -> None:
    url = {"DATABASE_URL": "postgresql://x"}
    assert Settings.from_env(url).embedder == "fastembed"
    assert Settings.from_env({**url, "EMBEDDER": "hashing"}).embedder == "hashing"
    with pytest.raises(ConfigError, match="EMBEDDER must be one of fastembed, hashing"):
        Settings.from_env({**url, "EMBEDDER": "openai"})


def test_llm_and_ui_settings() -> None:
    url = {"DATABASE_URL": "postgresql://x"}
    plain = Settings.from_env(url)
    assert (plain.generator, plain.ollama_model, plain.ui_dir) == ("", "llama3.2", "")
    custom = Settings.from_env(
        {**url, "GENERATOR": "ollama", "OLLAMA_MODEL": "qwen2.5", "UI_DIR": "/srv/ui"}
    )
    assert (custom.generator, custom.ollama_model, custom.ui_dir) == (
        "ollama",
        "qwen2.5",
        "/srv/ui",
    )
    with pytest.raises(ConfigError, match="GENERATOR must be empty or ollama"):
        Settings.from_env({**url, "GENERATOR": "openai"})
