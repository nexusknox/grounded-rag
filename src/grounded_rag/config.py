"""Settings, read once from the environment.

Startup fails with a clear message when a required setting is missing, instead of
failing later on the first request.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass


class ConfigError(Exception):
    """A required setting is missing or invalid."""


EMBEDDERS = ("fastembed", "hashing")
GENERATORS = ("", "ollama")


@dataclass(frozen=True)
class Settings:
    database_url: str
    embedder: str = "fastembed"
    generator: str = ""  # "" = extractive answers only; "ollama" enables mode "llm"
    ollama_model: str = "llama3.2"
    ollama_url: str = "http://localhost:11434"
    ui_dir: str = ""  # built web UI to serve at /; empty = API only

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if env is None else env
        url = env.get("DATABASE_URL", "").strip()
        if not url:
            raise ConfigError(
                "DATABASE_URL is not set. Example: "
                "postgresql://rag:rag@localhost:5432/rag (see docker-compose.yml)"
            )
        if not url.startswith(("postgresql://", "postgres://")):
            raise ConfigError("DATABASE_URL must be a postgresql:// URL")
        embedder = env.get("EMBEDDER", "fastembed").strip() or "fastembed"
        if embedder not in EMBEDDERS:
            raise ConfigError(f"EMBEDDER must be one of {', '.join(EMBEDDERS)}")
        generator = env.get("GENERATOR", "").strip()
        if generator not in GENERATORS:
            raise ConfigError("GENERATOR must be empty or ollama")
        return cls(
            database_url=url,
            embedder=embedder,
            generator=generator,
            ollama_model=env.get("OLLAMA_MODEL", "").strip() or "llama3.2",
            ollama_url=env.get("OLLAMA_URL", "").strip() or "http://localhost:11434",
            ui_dir=env.get("UI_DIR", "").strip(),
        )
