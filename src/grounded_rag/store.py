"""Save parsed documents to PostgreSQL.

A document and its blocks are written in one transaction, so a failure leaves neither.
Duplicates are detected by content hash with INSERT ... ON CONFLICT, which stays correct
when two uploads of the same document arrive at the same moment; a check-then-insert
would let both through.
"""

from __future__ import annotations

from dataclasses import dataclass

import psycopg

from grounded_rag.parse import Block, ParsedDocument, display_name


@dataclass(frozen=True)
class Saved:
    document_id: int
    created: bool  # False when the same content was already stored


def save_document(conn: psycopg.Connection, filename: str, parsed: ParsedDocument) -> Saved:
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
            existing = conn.execute(
                "SELECT id FROM documents WHERE content_sha256 = %s", (parsed.content_sha256,)
            ).fetchone()
            assert existing is not None  # noqa: S101 - the conflict means the row exists
            return Saved(document_id=int(existing[0]), created=False)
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
    return Saved(document_id=document_id, created=True)


def load_blocks(conn: psycopg.Connection, document_id: int) -> list[Block]:
    rows = conn.execute(
        "SELECT kind, text, level, page FROM document_blocks"
        " WHERE document_id = %s ORDER BY position",
        (document_id,),
    ).fetchall()
    return [Block(kind, text, level, page) for kind, text, level, page in rows]
