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


@dataclass(frozen=True)
class Settings:
    database_url: str
    embedder: str = "fastembed"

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
        return cls(database_url=url, embedder=embedder)
