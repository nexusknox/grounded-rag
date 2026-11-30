"""Upload to stored chunks: parse, chunk and save in one call."""

from __future__ import annotations

import psycopg

from grounded_rag.chunk import DEFAULT_MAX_WORDS, chunk_blocks
from grounded_rag.parse import parse
from grounded_rag.store import Saved, save_document


def ingest(
    conn: psycopg.Connection, filename: str, data: bytes, max_words: int = DEFAULT_MAX_WORDS
) -> Saved:
    """Parse the upload, split it into chunks and store everything in one transaction.

    Raises IngestError (from parse) with a user-facing reason if the file is refused.
    """
    parsed = parse(data, filename)
    return save_document(conn, filename, parsed, chunk_blocks(parsed.blocks, max_words))
