"""Migration runner: order, idempotence, atomicity, locking and edit detection."""

import threading
from pathlib import Path

import psycopg
import pytest

from grounded_rag.migrations import (
    Migration,
    MigrationError,
    applied_versions,
    load_migrations,
    migrate,
)


def write(directory: Path, files: dict[str, str]) -> Path:
    directory.mkdir(exist_ok=True)
    for name, text in files.items():
        (directory / name).write_text(text)
    return directory


def test_shipped_migrations_enable_pgvector(database_url: str) -> None:
    applied = migrate(database_url)
    assert applied[0] == "0001_enable_pgvector.sql"
    assert applied == [m.name for m in load_migrations()]
    with psycopg.connect(database_url) as conn:
        assert conn.execute("SELECT '[1,2,3]'::vector <-> '[1,2,4]'::vector").fetchone() == (1.0,)


def test_migrating_twice_applies_nothing_the_second_time(database_url: str) -> None:
    migrate(database_url)
    assert migrate(database_url) == []


def test_files_apply_in_order_and_are_recorded(database_url: str, tmp_path: Path) -> None:
    folder = write(
        tmp_path / "m",
        {
            "0002_b.sql": "INSERT INTO t VALUES (2);",
            "0001_a.sql": "CREATE TABLE t (n int); INSERT INTO t VALUES (1);",
            "README.md": "not a migration",
        },
    )
    assert migrate(database_url, load_migrations(folder)) == ["0001_a.sql", "0002_b.sql"]
    with psycopg.connect(database_url) as conn:
        assert conn.execute("SELECT n FROM t ORDER BY n").fetchall() == [(1,), (2,)]
        assert set(applied_versions(conn)) == {1, 2}


def test_a_failing_migration_leaves_nothing_behind(database_url: str, tmp_path: Path) -> None:
    folder = write(
        tmp_path / "m",
        {
            "0001_ok.sql": "CREATE TABLE kept (n int);",
            "0002_bad.sql": "CREATE TABLE half (n int); SELECT 1/0;",
        },
    )
    with pytest.raises(psycopg.errors.DivisionByZero):
        migrate(database_url, load_migrations(folder))
    with psycopg.connect(database_url) as conn:
        assert set(applied_versions(conn)) == {1}
        assert conn.execute("SELECT to_regclass('half')").fetchone() == (None,)
    # Fixing the file and running again applies it.
    write(folder, {"0002_bad.sql": "CREATE TABLE half (n int);"})
    assert migrate(database_url, load_migrations(folder)) == ["0002_bad.sql"]


def test_a_migration_and_its_record_are_committed_together(database_url: str) -> None:
    # PostgreSQL already runs a multi-statement string atomically, so what the explicit
    # transaction adds is this: if recording the migration fails after its SQL succeeded,
    # the SQL is rolled back too, instead of leaving it applied but unrecorded (which would
    # make the next start re-run it).
    clash = Migration(
        1,
        "0001_clash.sql",
        "CREATE TABLE side_effect (n int);"
        " INSERT INTO schema_migrations (version, name, checksum) VALUES (1, 'x', 'y');",
    )
    with pytest.raises(psycopg.errors.UniqueViolation):
        migrate(database_url, [clash])
    with psycopg.connect(database_url) as conn:
        assert conn.execute("SELECT to_regclass('side_effect')").fetchone() == (None,)
        assert applied_versions(conn) == {}


def test_editing_an_applied_migration_is_refused(database_url: str, tmp_path: Path) -> None:
    folder = write(tmp_path / "m", {"0001_a.sql": "CREATE TABLE t (n int);"})
    migrate(database_url, load_migrations(folder))
    write(folder, {"0001_a.sql": "CREATE TABLE t (n bigint);"})
    with pytest.raises(MigrationError, match=r"0001_a\.sql was edited after it was applied"):
        migrate(database_url, load_migrations(folder))


def test_a_database_ahead_of_the_code_is_refused(database_url: str, tmp_path: Path) -> None:
    folder = write(tmp_path / "m", {"0001_a.sql": "SELECT 1;", "0002_b.sql": "SELECT 2;"})
    migrate(database_url, load_migrations(folder))
    (folder / "0002_b.sql").unlink()
    with pytest.raises(MigrationError, match=r"does not know: \[2\]"):
        migrate(database_url, load_migrations(folder))


@pytest.mark.parametrize(
    ("files", "message"),
    [
        ({"1_a.sql": "SELECT 1;"}, "expected a name like 0001_description.sql"),
        ({"0001_a.sql": "SELECT 1;", "0003_c.sql": "SELECT 1;"}, "expected migration 0002"),
    ],
)
def test_badly_named_or_missing_files(tmp_path: Path, files: dict[str, str], message: str) -> None:
    with pytest.raises(MigrationError, match=message):
        load_migrations(write(tmp_path / "m", files))


def test_two_instances_migrating_at_once_apply_each_file_once(database_url: str) -> None:
    # The slow migration holds the advisory lock long enough for the second runner to
    # arrive; without the lock both would try to create the table and one would fail.
    slow = [Migration(1, "0001_slow.sql", "SELECT pg_sleep(0.5); CREATE TABLE once (n int);")]
    results: list[list[str]] = []
    errors: list[BaseException] = []

    def run() -> None:
        try:
            results.append(migrate(database_url, slow))
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=run) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert sorted(results) == [[], ["0001_slow.sql"]]
