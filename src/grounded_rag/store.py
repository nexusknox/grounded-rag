"""Save parsed documents to PostgreSQL.

A document, its blocks, its chunks and their embeddings are written in one transaction,
so a failure leaves none of them.
Duplicates are detected by content hash with INSERT ... ON CONFLICT, which stays correct
when two uploads of the same document arrive at the same moment; a check-then-insert
would let both through.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass

import psycopg

from grounded_rag.chunk import Chunk
from grounded_rag.parse import Block, ParsedDocument, display_name


@dataclass(frozen=True)
class Saved:
    document_id: int
    created: bool  # False when the same content was already stored


@dataclass(frozen=True)
class Embeddings:
    """One vector per chunk, in chunk order, all from one model."""

    model: str
    dimensions: int
    vectors: Sequence[Sequence[float]]

    def __post_init__(self) -> None:
        if any(len(v) != self.dimensions for v in self.vectors):
            raise ValueError(f"every {self.model} vector must have {self.dimensions} values")


def vector_literal(vector: Sequence[float]) -> str:
    """pgvector's text format, so no driver adapter is needed."""
    return "[" + ",".join(repr(float(v)) for v in vector) + "]"


def find_document(conn: psycopg.Connection, content_sha256: str) -> int | None:
    row = conn.execute(
        "SELECT id FROM documents WHERE content_sha256 = %s", (content_sha256,)
    ).fetchone()
    return None if row is None else int(row[0])


def save_document(
    conn: psycopg.Connection,
    filename: str,
    parsed: ParsedDocument,
    chunks: list[Chunk],
    embeddings: Embeddings | None = None,
) -> Saved:
    if embeddings is not None and len(embeddings.vectors) != len(chunks):
        raise ValueError(f"{len(chunks)} chunks but {len(embeddings.vectors)} vectors")
    with conn.transaction():
        row = conn.execute(
            """
            INSERT INTO documents (filename, media_type, title, content_sha256, block_count)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (content_sha256) DO NOTHING
            RETURNING id
            """,
            (
                display_name(filename),
                parsed.media_type,
                parsed.title,
                parsed.content_sha256,
                len(parsed.blocks),
            ),
        ).fetchone()
        if row is None:
            existing = find_document(conn, parsed.content_sha256)
            assert existing is not None  # noqa: S101 - the conflict means the row exists
            return Saved(document_id=existing, created=False)
        document_id = int(row[0])
        with conn.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO document_blocks (document_id, position, kind, level, text, page)"
                " VALUES (%s, %s, %s, %s, %s, %s)",
                [
                    (document_id, position, b.kind, b.level, b.text, b.page)
                    for position, b in enumerate(parsed.blocks)
                ],
            )
            cursor.executemany(
                "INSERT INTO chunks (document_id, position, text, heading_path, heading_text,"
                " block_start, block_end, page_start, page_end)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
                [
                    (
                        document_id,
                        c.index,
                        c.text,
                        list(c.heading_path),
                        " > ".join(c.heading_path),
                        c.block_start,
                        c.block_end,
                        c.page_start,
                        c.page_end,
                    )
                    for c in chunks
                ],
            )
            if embeddings is not None:
                cursor.execute(
                    "INSERT INTO embedding_models (model, dimensions) VALUES (%s, %s)"
                    " ON CONFLICT (model) DO NOTHING",
                    (embeddings.model, embeddings.dimensions),
                )
                cursor.executemany(
                    "INSERT INTO chunk_embeddings"
                    " (document_id, position, model, dimensions, embedding)"
                    " VALUES (%s, %s, %s, %s, %s::vector)",
                    [
                        (
                            document_id,
                            c.index,
                            embeddings.model,
                            embeddings.dimensions,
                            vector_literal(vector),
                        )
                        for c, vector in zip(chunks, embeddings.vectors, strict=True)
                    ],
                )
    return Saved(document_id=document_id, created=True)


def load_blocks(conn: psycopg.Connection, document_id: int) -> list[Block]:
    rows = conn.execute(
        "SELECT kind, text, level, page FROM document_blocks"
        " WHERE document_id = %s ORDER BY position",
        (document_id,),
    ).fetchall()
    return [Block(kind, text, level, page) for kind, text, level, page in rows]


def load_chunks(conn: psycopg.Connection, document_id: int) -> list[Chunk]:
    rows = conn.execute(
        "SELECT position, text, heading_path, block_start, block_end, page_start, page_end"
        " FROM chunks WHERE document_id = %s ORDER BY position",
        (document_id,),
    ).fetchall()
    return [
        Chunk(index, text, tuple(path), block_start, block_end, page_start, page_end)
        for index, text, path, block_start, block_end, page_start, page_end in rows
    ]


def load_embeddings(conn: psycopg.Connection, document_id: int, model: str) -> list[list[float]]:
    rows = conn.execute(
        "SELECT embedding::text FROM chunk_embeddings"
        " WHERE document_id = %s AND model = %s ORDER BY position",
        (document_id, model),
    ).fetchall()
    return [json.loads(text) for (text,) in rows]


@dataclass(frozen=True)
class DocumentInfo:
    id: int
    filename: str
    title: str
    media_type: str
    chunks: int
    created_at: str  # ISO 8601


_DOCUMENT_INFO = """
    SELECT d.id, d.filename, d.title, d.media_type,
           (SELECT count(*) FROM chunks c WHERE c.document_id = d.id), d.created_at
    FROM documents d
"""


def _info(row: tuple) -> DocumentInfo:  # type: ignore[type-arg]
    document_id, filename, title, media_type, chunks, created = row
    return DocumentInfo(
        int(document_id), filename, title, media_type, int(chunks), created.isoformat()
    )


def list_documents(conn: psycopg.Connection) -> list[DocumentInfo]:
    rows = conn.execute(_DOCUMENT_INFO + " ORDER BY d.created_at DESC, d.id DESC").fetchall()
    return [_info(row) for row in rows]


def get_document(conn: psycopg.Connection, document_id: int) -> DocumentInfo | None:
    row = conn.execute(_DOCUMENT_INFO + " WHERE d.id = %s", (document_id,)).fetchone()
    return None if row is None else _info(row)


def delete_document(conn: psycopg.Connection, document_id: int) -> bool:
    """Delete a document with its blocks, chunks and embeddings; False if it did not exist."""
    row = conn.execute("DELETE FROM documents WHERE id = %s RETURNING id", (document_id,))
    return row.fetchone() is not None
