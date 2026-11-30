"""Saving documents: all-or-nothing writes and duplicate detection, including under races."""

import threading
from collections.abc import Iterator

import psycopg
import pytest

from documents import make_docx, make_pdf
from grounded_rag.chunk import Chunk, chunk_blocks
from grounded_rag.ingest import ingest
from grounded_rag.migrations import migrate
from grounded_rag.parse import Block, ParsedDocument, parse
from grounded_rag.store import Saved, load_blocks, load_chunks, save_document


@pytest.fixture
def conn(database_url: str) -> Iterator[psycopg.Connection]:
    migrate(database_url)
    with psycopg.connect(database_url, autocommit=True) as connection:
        yield connection


def test_save_and_load_round_trip(conn: psycopg.Connection) -> None:
    parsed = parse(make_docx(), "handbook.docx")
    saved = ingest(conn, "../uploads/handbook.docx", make_docx())
    assert saved.created
    assert load_blocks(conn, saved.document_id) == parsed.blocks
    assert load_chunks(conn, saved.document_id) == chunk_blocks(parsed.blocks)
    row = conn.execute(
        "SELECT filename, media_type, title, block_count FROM documents WHERE id = %s",
        (saved.document_id,),
    ).fetchone()
    assert row == ("handbook.docx", "application/docx", "Support handbook", len(parsed.blocks))


def test_the_same_content_is_stored_once(conn: psycopg.Connection) -> None:
    first = ingest(conn, "a.md", b"# Title\n\nBody.")
    again = ingest(conn, "renamed.md", b"#  Title\n\nBody.\n")
    assert again == Saved(document_id=first.document_id, created=False)
    assert conn.execute("SELECT count(*) FROM documents").fetchone() == (1,)
    assert conn.execute("SELECT count(*) FROM chunks").fetchone() == (1,)


def test_a_failed_save_leaves_no_document(conn: psycopg.Connection) -> None:
    # The second block breaks a database constraint (level must be 0-9), after the
    # document row was inserted; the transaction must take the document back out.
    bad = ParsedDocument(
        "text/markdown", "Title", [Block("heading", "Title", 1), Block("list_item", "x", 42)]
    )
    with pytest.raises(psycopg.errors.CheckViolation):
        save_document(conn, "bad.md", bad, [])
    assert conn.execute("SELECT count(*) FROM documents").fetchone() == (0,)


def test_a_chunk_that_fails_takes_the_document_and_blocks_with_it(
    conn: psycopg.Connection,
) -> None:
    parsed = parse(b"# Title\n\nBody.", "a.md")
    stray = Chunk(
        0, "Body.", ("Title",), block_start=1, block_end=7, page_start=None, page_end=None
    )
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        save_document(conn, "a.md", parsed, [stray])  # block 7 does not exist
    assert conn.execute("SELECT count(*) FROM documents").fetchone() == (0,)
    assert conn.execute("SELECT count(*) FROM document_blocks").fetchone() == (0,)


def test_simultaneous_uploads_of_one_document_store_it_once(database_url: str) -> None:
    migrate(database_url)
    data = make_docx()
    results: list[Saved] = []
    errors: list[BaseException] = []
    start = threading.Barrier(4)

    def upload() -> None:
        try:
            with psycopg.connect(database_url, autocommit=True) as own:
                start.wait()
                results.append(ingest(own, "handbook.docx", data))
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
    with psycopg.connect(database_url) as check:
        assert check.execute("SELECT count(*) FROM chunks").fetchone() == (
            len(chunk_blocks(parse(data, "handbook.docx").blocks)),
        )


def test_pdf_pages_survive_storage(conn: psycopg.Connection) -> None:
    data = make_pdf([["Return policy."], ["Shipping policy."]])
    saved = ingest(conn, "policy.pdf", data, max_words=10)
    stored = load_chunks(conn, saved.document_id)
    assert stored == chunk_blocks(parse(data, "policy.pdf").blocks, max_words=10)
    assert [(c.page_start, c.page_end) for c in stored] == [(1, 2)]
