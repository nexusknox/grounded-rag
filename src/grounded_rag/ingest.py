"""Upload to searchable chunks: parse, chunk, embed and save in one call."""

from __future__ import annotations

import psycopg

from grounded_rag.chunk import chunk_blocks
from grounded_rag.embed import Embedder
from grounded_rag.parse import parse
from grounded_rag.retrieve import ensure_vector_index
from grounded_rag.store import Embeddings, Saved, find_document, save_document


def ingest(conn: psycopg.Connection, filename: str, data: bytes, embedder: Embedder) -> Saved:
    """Parse the upload, split it into chunks sized for the embedder, embed them and store
    everything in one transaction.

    A document already stored (same content) is returned without being embedded again.
    That check is only a shortcut: if the same document is being ingested at the same
    moment, the database constraint still keeps a single copy.

    Raises IngestError (from parse) with a user-facing reason if the file is refused.
    """
    parsed = parse(data, filename)
    existing = find_document(conn, parsed.content_sha256)
    if existing is not None:
        return Saved(document_id=existing, created=False)
    chunks = chunk_blocks(parsed.blocks, embedder.chunk_size, embedder.count)
    vectors = embedder.embed_passages([chunk.embedding_text() for chunk in chunks])
    embeddings = Embeddings(embedder.model, embedder.dimensions, vectors)
    saved = save_document(conn, filename, parsed, chunks, embeddings)
    ensure_vector_index(conn, embedder.model, embedder.dimensions)
    return saved
