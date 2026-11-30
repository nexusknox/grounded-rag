"""Saving documents: all-or-nothing writes and duplicate detection, including under races."""

import threading
from collections.abc import Iterator

import psycopg
import pytest

from documents import make_docx
from grounded_rag.migrations import migrate
from grounded_rag.parse import Block, ParsedDocument, parse
from grounded_rag.store import Saved, load_blocks, save_document


@pytest.fixture
def conn(database_url: str) -> Iterator[psycopg.Connection]:
    migrate(database_url)
    with psycopg.connect(database_url, autocommit=True) as connection:
        yield connection


def test_save_and_load_round_trip(conn: psycopg.Connection) -> None:
    parsed = parse(make_docx(), "handbook.docx")
    saved = save_document(conn, "../uploads/handbook.docx", parsed)
    assert saved.created
    assert load_blocks(conn, saved.document_id) == parsed.blocks
    row = conn.execute(
        "SELECT filename, media_type, title, block_count FROM documents WHERE id = %s",
        (saved.document_id,),
    ).fetchone()
    assert row == ("handbook.docx", "application/docx", "Support handbook", len(parsed.blocks))


def test_the_same_content_is_stored_once(conn: psycopg.Connection) -> None:
    first = save_document(conn, "a.md", parse(b"# Title\n\nBody.", "a.md"))
    again = save_document(conn, "renamed.md", parse(b"#  Title\n\nBody.\n", "renamed.md"))
    assert again == Saved(document_id=first.document_id, created=False)
    assert conn.execute("SELECT count(*) FROM documents").fetchone() == (1,)


def test_a_failed_save_leaves_no_document(conn: psycopg.Connection) -> None:
    # The second block breaks a database constraint (level must be 0-9), after the
    # document row was inserted; the transaction must take the document back out.
    bad = ParsedDocument(
        "text/markdown", "Title", [Block("heading", "Title", 1), Block("list_item", "x", 42)]
    )
    with pytest.raises(psycopg.errors.CheckViolation):
        save_document(conn, "bad.md", bad)
    assert conn.execute("SELECT count(*) FROM documents").fetchone() == (0,)


def test_simultaneous_uploads_of_one_document_store_it_once(database_url: str) -> None:
    migrate(database_url)
    parsed = parse(make_docx(), "handbook.docx")
    results: list[Saved] = []
    errors: list[BaseException] = []
    start = threading.Barrier(4)

    def upload() -> None:
        try:
            with psycopg.connect(database_url, autocommit=True) as own:
                start.wait()
                results.append(save_document(own, "handbook.docx", parsed))
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=upload) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert sum(r.created for r in results) == 1
    assert len({r.document_id for r in results}) == 1
