"""Apply the SQL files in sql/ to the database, in order, once each.

Rules:

* files are named NNNN_description.sql and applied in number order;
* each file runs in its own transaction, recorded in schema_migrations with a checksum,
  so a failed migration leaves nothing half-applied and is retried next time;
* a PostgreSQL advisory lock is held while migrating, so two app instances starting
  at once cannot both apply the same file;
* if a file that was already applied has since been edited, migrating stops: the
  database would no longer match the code, and the fix is a new migration, not an edit.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

import psycopg

# Any constant works; it only has to be the same for every instance of this app.
ADVISORY_LOCK_KEY = 0x6772_6167  # "grag"
_FILE = re.compile(r"^(\d{4})_[a-z0-9_]+\.sql$")


class MigrationError(Exception):
    """The migrations cannot be applied as they stand."""


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    sql: str

    @property
    def checksum(self) -> str:
        return hashlib.sha256(self.sql.encode()).hexdigest()


def load_migrations(directory: Path | None = None) -> list[Migration]:
    """The migration files, in version order. Malformed names and gaps are errors."""
    source = directory or Path(str(files("grounded_rag") / "sql"))
    found = []
    for path in sorted(source.iterdir()):
        if path.suffix != ".sql":
            continue
        match = _FILE.match(path.name)
        if not match:
            raise MigrationError(f"{path.name}: expected a name like 0001_description.sql")
        found.append(Migration(int(match[1]), path.name, path.read_text(encoding="utf-8")))
    for expected, migration in enumerate(found, start=1):
        if migration.version != expected:
            raise MigrationError(f"expected migration {expected:04d}, found {migration.name}")
    return found


def _ensure_table(conn: psycopg.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version    integer PRIMARY KEY,
            name       text NOT NULL,
            checksum   text NOT NULL,
            applied_at timestamptz NOT NULL DEFAULT now()
        )
        """
    )


def applied_versions(conn: psycopg.Connection) -> dict[int, str]:
    """version -> checksum of every migration recorded as applied."""
    _ensure_table(conn)
    rows = conn.execute("SELECT version, checksum FROM schema_migrations").fetchall()
    return {int(version): str(checksum) for version, checksum in rows}


def pending(conn: psycopg.Connection, migrations: list[Migration]) -> list[Migration]:
    """Migrations not yet applied. Raises if an applied one was edited."""
    applied = applied_versions(conn)
    for migration in migrations:
        recorded = applied.get(migration.version)
        if recorded is not None and recorded != migration.checksum:
            raise MigrationError(
                f"{migration.name} was edited after it was applied; add a new migration instead"
            )
    unknown = sorted(set(applied) - {m.version for m in migrations})
    if unknown:
        raise MigrationError(f"the database has migrations this code does not know: {unknown}")
    return [m for m in migrations if m.version not in applied]


def migrate(database_url: str, migrations: list[Migration] | None = None) -> list[str]:
    """Apply pending migrations; return the names applied (empty when up to date)."""
    migrations = load_migrations() if migrations is None else migrations
    applied: list[str] = []
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute("SELECT pg_advisory_lock(%s)", (ADVISORY_LOCK_KEY,))
        try:
            for migration in pending(conn, migrations):
                with conn.transaction():
                    # Bytes: a file may hold several statements, and the text is ours,
                    # not user input, so it is sent as-is.
                    conn.execute(migration.sql.encode())
                    conn.execute(
                        "INSERT INTO schema_migrations (version, name, checksum)"
                        " VALUES (%s, %s, %s)",
                        (migration.version, migration.name, migration.checksum),
                    )
                applied.append(migration.name)
        finally:
            conn.execute("SELECT pg_advisory_unlock(%s)", (ADVISORY_LOCK_KEY,))
    return applied
