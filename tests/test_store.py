"""Saving documents: all-or-nothing writes and duplicate detection, including under races."""

import threading
from collections.abc import Iterator, Sequence

import psycopg
import pytest

from documents import make_docx, make_pdf
from grounded_rag.chunk import Chunk, chunk_blocks
from grounded_rag.embed import HashingEmbedder
from grounded_rag.ingest import ingest
from grounded_rag.migrations import migrate
from grounded_rag.parse import Block, ParsedDocument, parse
from grounded_rag.store import (
    Embeddings,
    Saved,
    load_blocks,
    load_chunks,
    load_embeddings,
    save_document,
)


@pytest.fixture
def conn(database_url: str) -> Iterator[psycopg.Connection]:
    migrate(database_url)
    with psycopg.connect(database_url, autocommit=True) as connection:
        yield connection


def test_save_and_load_round_trip(conn: psycopg.Connection, embedder: HashingEmbedder) -> None:
    parsed = parse(make_docx(), "handbook.docx")
    saved = ingest(conn, "../uploads/handbook.docx", make_docx(), embedder)
    assert saved.created
    assert load_blocks(conn, saved.document_id) == parsed.blocks
    chunks = load_chunks(conn, saved.document_id)
    assert chunks == chunk_blocks(parsed.blocks, embedder.chunk_size, embedder.count)
    stored = load_embeddings(conn, saved.document_id, embedder.model)
    expected = embedder.embed_passages([c.embedding_text() for c in chunks])
    assert len(stored) == len(chunks)
    # pgvector stores 32-bit floats, so compare with a float32-sized tolerance.
    assert all(
        abs(a - b) < 1e-6
        for got, want in zip(stored, expected, strict=True)
        for a, b in zip(got, want, strict=True)
    )
    row = conn.execute(
        "SELECT filename, media_type, title, block_count FROM documents WHERE id = %s",
        (saved.document_id,),
    ).fetchone()
    assert row == ("handbook.docx", "application/docx", "Support handbook", len(parsed.blocks))


def test_the_same_content_is_stored_once(
    conn: psycopg.Connection, embedder: HashingEmbedder
) -> None:
    first = ingest(conn, "a.md", b"# Title\n\nBody.", embedder)
    again = ingest(conn, "renamed.md", b"#  Title\n\nBody.\n", embedder)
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
                results.append(ingest(own, "handbook.docx", data, HashingEmbedder()))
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
        expected = (len(chunk_blocks(parse(data, "handbook.docx").blocks)),)
        assert check.execute("SELECT count(*) FROM chunks").fetchone() == expected
        assert check.execute("SELECT count(*) FROM chunk_embeddings").fetchone() == expected


def test_pdf_pages_survive_storage(conn: psycopg.Connection) -> None:
    data = make_pdf([["Return policy."], ["Shipping policy."]])
    saved = ingest(conn, "policy.pdf", data, HashingEmbedder(chunk_size=10))
    stored = load_chunks(conn, saved.document_id)
    assert stored == chunk_blocks(parse(data, "policy.pdf").blocks, max_size=10)
    assert [(c.page_start, c.page_end) for c in stored] == [(1, 2)]


class CountingEmbedder(HashingEmbedder):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls += 1
        return super().embed_passages(texts)


def test_a_document_already_stored_is_not_embedded_again(conn: psycopg.Connection) -> None:
    spy = CountingEmbedder()
    first = ingest(conn, "a.md", b"# Title\n\nBody.", spy)
    again = ingest(conn, "b.md", b"# Title\n\nBody.", spy)
    assert (spy.calls, again) == (1, Saved(first.document_id, created=False))


def test_vectors_must_match_the_chunks(conn: psycopg.Connection) -> None:
    parsed = parse(b"# Title\n\nBody.", "a.md")
    chunks = chunk_blocks(parsed.blocks)
    with pytest.raises(ValueError, match="1 chunks but 2 vectors"):
        save_document(conn, "a.md", parsed, chunks, Embeddings("m", 2, [[1, 0], [0, 1]]))
    with pytest.raises(ValueError, match="every m vector must have 3 values"):
        Embeddings("m", 3, [[1, 0]])


def test_one_model_name_cannot_have_two_vector_sizes(conn: psycopg.Connection) -> None:
    ingest(conn, "a.md", b"# A\n\nFirst.", HashingEmbedder(dimensions=8))
    impostor = HashingEmbedder(dimensions=16)
    impostor.model = "hashing-8"  # same name, different size
    # Refused by the model's HNSW index (it casts to 8 dimensions) or, without one, by
    # the foreign key to embedding_models; either way nothing is stored.
    with pytest.raises((psycopg.errors.DataException, psycopg.errors.ForeignKeyViolation)):
        ingest(conn, "b.md", b"# B\n\nSecond.", impostor)
    assert conn.execute("SELECT count(*) FROM documents").fetchone() == (1,)


def test_the_database_rejects_a_vector_of_the_wrong_size(conn: psycopg.Connection) -> None:
    ingest(conn, "a.md", b"# A\n\nFirst.", HashingEmbedder(dimensions=8))
    with pytest.raises(psycopg.errors.CheckViolation):
        conn.execute("UPDATE chunk_embeddings SET embedding = '[1,2,3]' WHERE model = 'hashing-8'")


def test_chunks_are_sized_by_the_embedder(conn: psycopg.Connection) -> None:
    small = HashingEmbedder(chunk_size=12)
    body = " ".join(f"Sentence {i} is here." for i in range(20))
    saved = ingest(conn, "long.md", f"# Guide\n\n{body}\n".encode(), small)
    chunks = load_chunks(conn, saved.document_id)
    assert len(chunks) > 1
    assert all(small.count(c.embedding_text()) <= 12 for c in chunks)


def test_without_an_index_the_foreign_key_still_holds_one_size_per_model(
    conn: psycopg.Connection,
) -> None:
    first = parse(b"# A\n\nFirst.", "a.md")
    second = parse(b"# B\n\nSecond.", "b.md")
    save_document(conn, "a.md", first, chunk_blocks(first.blocks), Embeddings("m", 2, [[1, 0]]))
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        save_document(
            conn, "b.md", second, chunk_blocks(second.blocks), Embeddings("m", 3, [[1, 0, 0]])
        )
