"""Find the chunks that best match a question: vector search, keyword search, or both.

Hybrid retrieval runs the two searches separately and merges their rankings with
reciprocal-rank fusion (RRF): a chunk scores 1 / (60 + rank) for each list it appears
in. RRF uses only ranks, so the two very different scores (cosine distance and
ts_rank) never have to be put on one scale.

Why both: vectors find passages that mean the same thing in other words ("money back"
for "refund"); keyword search finds exact terms that embeddings blur, such as invoice
numbers, error codes and product names.

Vector search uses an HNSW index built for one model. Its vectors live in a column with
no fixed size, so the index is on a cast to the model's size, limited to that model's
rows; queries repeat the same cast and condition, with the model written into the SQL
as a literal, so PostgreSQL can match the query to the index.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import psycopg
from psycopg import sql

from grounded_rag.embed import Embedder
from grounded_rag.store import vector_literal

Mode = Literal["hybrid", "vector", "keyword"]

RRF_K = 60
MAX_HNSW_DIMENSIONS = 2000  # pgvector's limit for indexing the vector type


@dataclass(frozen=True)
class Hit:
    document_id: int
    position: int
    filename: str
    heading_path: tuple[str, ...]
    text: str
    page_start: int | None
    page_end: int | None
    score: float
    vector_rank: int | None  # 1-based rank in each list; None if absent from it
    keyword_rank: int | None


ChunkKey = tuple[int, int]  # (document_id, position)


def index_name(model: str) -> str:
    return "chunk_embeddings_hnsw_" + hashlib.sha256(model.encode()).hexdigest()[:12]


def _cast(dimensions: int) -> sql.Composable:
    return sql.SQL("vector({})").format(sql.Literal(dimensions))


def ensure_vector_index(conn: psycopg.Connection, model: str, dimensions: int) -> None:
    """Create the HNSW index for this model if it does not exist yet (safe to repeat)."""
    if not 0 < dimensions <= MAX_HNSW_DIMENSIONS:
        raise ValueError(f"HNSW indexes support 1-{MAX_HNSW_DIMENSIONS} dimensions")
    with conn.transaction():
        # Two processes creating the same index at once would otherwise race.
        conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (index_name(model),))
        conn.execute(
            sql.SQL(
                "CREATE INDEX IF NOT EXISTS {name} ON chunk_embeddings"
                " USING hnsw ((embedding::{cast}) vector_cosine_ops) WHERE model = {model}"
            ).format(
                name=sql.Identifier(index_name(model)),
                cast=_cast(dimensions),
                model=sql.Literal(model),
            )
        )


def vector_query(model: str, dimensions: int) -> sql.Composed:
    """Nearest chunks by cosine distance; parameters: query vector, limit."""
    return sql.SQL(
        "SELECT document_id, position FROM chunk_embeddings WHERE model = {model}"
        " ORDER BY embedding::{cast} <=> %s::{cast} LIMIT %s"
    ).format(model=sql.Literal(model), cast=_cast(dimensions))


def vector_search(
    conn: psycopg.Connection, embedder: Embedder, question: str, limit: int
) -> list[ChunkKey]:
    query = vector_query(embedder.model, embedder.dimensions)
    vector = vector_literal(embedder.embed_query(question))
    return [(int(d), int(p)) for d, p in conn.execute(query, (vector, limit)).fetchall()]


# plainto_tsquery joins words with AND, so a question would only match chunks containing
# every word. Swapping AND for OR lets any word match; ts_rank_cd then ranks chunks with
# more (and closer) matches higher. plainto_tsquery emits only lexemes and &, never other
# operators, so the swap is safe.
_KEYWORD_SQL = """
    WITH q AS (
        SELECT to_tsquery('english', replace(plainto_tsquery('english', %s)::text, '&', '|'))
            AS query
    )
    SELECT document_id, position
    FROM chunks, q
    WHERE search @@ q.query
    ORDER BY ts_rank_cd(search, q.query) DESC, document_id, position
    LIMIT %s
"""


def keyword_search(conn: psycopg.Connection, question: str, limit: int) -> list[ChunkKey]:
    rows = conn.execute(_KEYWORD_SQL, (question, limit)).fetchall()
    return [(int(d), int(p)) for d, p in rows]


def fuse(rankings: Sequence[Sequence[ChunkKey]], k: int = RRF_K) -> list[tuple[ChunkKey, float]]:
    """Reciprocal-rank fusion; ties are broken by key so results are deterministic."""
    scores: dict[ChunkKey, float] = defaultdict(float)
    for ranking in rankings:
        for rank, key in enumerate(ranking, start=1):
            scores[key] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def _load_hits(
    conn: psycopg.Connection,
    scored: list[tuple[ChunkKey, float]],
    vector: list[ChunkKey],
    keyword: list[ChunkKey],
) -> list[Hit]:
    if not scored:
        return []
    keys = [key for key, _ in scored]
    rows = conn.execute(
        """
        SELECT c.document_id, c.position, d.filename, c.heading_path, c.text,
               c.page_start, c.page_end
        FROM chunks c JOIN documents d ON d.id = c.document_id
        WHERE (c.document_id, c.position) IN (SELECT * FROM unnest(%s::bigint[], %s::int[]))
        """,
        ([d for d, _ in keys], [p for _, p in keys]),
    ).fetchall()
    by_key = {(int(r[0]), int(r[1])): r for r in rows}
    vector_ranks = {key: rank for rank, key in enumerate(vector, start=1)}
    keyword_ranks = {key: rank for rank, key in enumerate(keyword, start=1)}
    hits = []
    for key, score in scored:
        _, _, filename, path, text, page_start, page_end = by_key[key]
        hits.append(
            Hit(
                document_id=key[0],
                position=key[1],
                filename=filename,
                heading_path=tuple(path),
                text=text,
                page_start=page_start,
                page_end=page_end,
                score=score,
                vector_rank=vector_ranks.get(key),
                keyword_rank=keyword_ranks.get(key),
            )
        )
    return hits


def retrieve(
    conn: psycopg.Connection,
    embedder: Embedder,
    question: str,
    *,
    k: int = 5,
    mode: Mode = "hybrid",
    candidates: int = 20,
) -> list[Hit]:
    """The k best chunks for the question. Each search contributes up to `candidates`."""
    if not question.strip():
        return []
    if k < 1 or candidates < k:
        raise ValueError("need 1 <= k <= candidates")
    vector = vector_search(conn, embedder, question, candidates) if mode != "keyword" else []
    keyword = keyword_search(conn, question, candidates) if mode != "vector" else []
    return _load_hits(conn, fuse([vector, keyword])[:k], vector, keyword)
