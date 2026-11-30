"""Retrieval: keyword search, vector search, rank fusion, and index use."""

import threading
from collections.abc import Iterator

import psycopg
import pytest
from psycopg import sql

from grounded_rag.embed import HashingEmbedder
from grounded_rag.ingest import ingest
from grounded_rag.migrations import migrate
from grounded_rag.retrieve import (
    ensure_vector_index,
    fuse,
    index_name,
    keyword_search,
    retrieve,
    vector_query,
    vector_search,
)
from grounded_rag.store import vector_literal

DOCUMENTS = {
    "returns.md": b"# Returns\n\n## Refunds\n\nRefunds are issued within 14 days of the"
    b" return arriving.\n\n## Exchanges\n\nItems can be exchanged for a different size.\n",
    "shipping.md": b"# Shipping\n\nOrders ship in two days. Tracking numbers are emailed.\n",
    "billing.md": b"# Billing incidents\n\nInvoice INV-2024-000173 was charged twice and"
    b" then refunded.\n",
}


@pytest.fixture
def conn(database_url: str, embedder: HashingEmbedder) -> Iterator[psycopg.Connection]:
    migrate(database_url)
    with psycopg.connect(database_url, autocommit=True) as connection:
        for filename, data in DOCUMENTS.items():
            ingest(connection, filename, data, embedder)
        yield connection


def heading(conn: psycopg.Connection, key: tuple[int, int]) -> str:
    row = conn.execute(
        "SELECT heading_text FROM chunks WHERE document_id = %s AND position = %s", key
    ).fetchone()
    assert row is not None
    return str(row[0])


# ------------------------------------------------------------------------------ fusion


def test_fusion_rewards_chunks_found_by_both_searches() -> None:
    a, b, c = (1, 0), (2, 0), (3, 0)
    fused = fuse([[a, b], [b, c]])
    assert [key for key, _ in fused] == [b, a, c]
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1][1] == pytest.approx(1 / 61)
    assert fused[2][1] == pytest.approx(1 / 62)


def test_fusion_breaks_ties_the_same_way_every_time() -> None:
    assert [key for key, _ in fuse([[(2, 0)], [(1, 0)]])] == [(1, 0), (2, 0)]
    assert fuse([[], []]) == []


# ------------------------------------------------------------------------------ keyword


def test_keyword_search_matches_word_forms(conn: psycopg.Connection) -> None:
    # "refund" matches "Refunds" and "refunded" through English stemming.
    found = [heading(conn, key) for key in keyword_search(conn, "refund", 10)]
    assert sorted(found) == ["Billing incidents", "Returns > Refunds"]


def test_a_match_in_the_heading_outranks_one_in_the_body(conn: psycopg.Connection) -> None:
    # The word appears once in each chunk: in a heading in one, in body text in the
    # other. The heading chunk is stored last, so ordering by insertion would put it
    # second; only the heading weight can put it first.
    embedder = HashingEmbedder()
    ingest(conn, "notes.md", b"# Notes\n\nAsk about the warranty at the desk.\n", embedder)
    ingest(conn, "warranty.md", b"# Warranty\n\nCovers defects for a year.\n", embedder)
    found = [heading(conn, key) for key in keyword_search(conn, "warranty", 10)]
    assert found == ["Warranty", "Notes"]


def test_more_matches_rank_higher(conn: psycopg.Connection) -> None:
    # Both chunks mention refunds only in body text: once in "Billing incidents", three
    # times in "Policy", which is stored after it. ("Returns > Refunds" ranks above both:
    # its match is in the heading.)
    policy = b"# Policy\n\nA refund is a refund; refund requests need a receipt.\n"
    ingest(conn, "policy.md", policy, HashingEmbedder())
    found = [heading(conn, key) for key in keyword_search(conn, "refund", 10)]
    assert found == ["Returns > Refunds", "Policy", "Billing incidents"]


def test_any_word_of_the_question_can_match(conn: psycopg.Connection) -> None:
    found = {heading(conn, key) for key in keyword_search(conn, "tracking for my refund", 10)}
    assert found == {"Shipping", "Billing incidents", "Returns > Refunds"}


def test_exact_identifiers_are_found(conn: psycopg.Connection) -> None:
    found = keyword_search(conn, "what happened with INV-2024-000173?", 10)
    assert heading(conn, found[0]) == "Billing incidents"


def test_a_question_of_only_stop_words_matches_nothing(conn: psycopg.Connection) -> None:
    assert keyword_search(conn, "the of and", 10) == []


# ------------------------------------------------------------------------------ vector


def test_vector_search_orders_by_similarity(
    conn: psycopg.Connection, embedder: HashingEmbedder
) -> None:
    found = vector_search(conn, embedder, "exchanged for a different size", 10)
    assert heading(conn, found[0]) == "Returns > Exchanges"
    assert len(found) == 4  # every chunk, nearest first


def test_only_the_embedders_own_vectors_are_searched(
    conn: psycopg.Connection, embedder: HashingEmbedder
) -> None:
    other = HashingEmbedder(dimensions=64)
    saved = ingest(conn, "other.md", b"# Other\n\nA different size of model.\n", other)
    assert all(d != saved.document_id for d, _ in vector_search(conn, embedder, "size", 10))
    assert {d for d, _ in vector_search(conn, other, "size", 10)} == {saved.document_id}


def test_vector_search_uses_the_hnsw_index(
    conn: psycopg.Connection, embedder: HashingEmbedder
) -> None:
    # With a few rows, scanning and sorting is cheapest, so turn those off: this checks
    # that the index CAN serve the exact query vector_search sends (same cast, same
    # model condition), which is what decides whether it is used on a large table.
    conn.execute("SET enable_seqscan = off")
    conn.execute("SET enable_sort = off")
    query = vector_query(embedder.model, embedder.dimensions)
    vector = vector_literal(embedder.embed_query("size"))
    plan = conn.execute(sql.SQL("EXPLAIN ") + query, (vector, 5)).fetchall()
    assert index_name(embedder.model) in "\n".join(row[0] for row in plan)


def test_keyword_search_uses_the_gin_index(conn: psycopg.Connection) -> None:
    conn.execute("SET enable_seqscan = off")
    plan = conn.execute(
        "EXPLAIN SELECT 1 FROM chunks WHERE search @@ to_tsquery('english', 'refund')"
    ).fetchall()
    assert "chunks_search" in "\n".join(row[0] for row in plan)


def test_creating_the_index_twice_at_once_is_safe(
    database_url: str, embedder: HashingEmbedder
) -> None:
    migrate(database_url)
    errors: list[BaseException] = []
    start = threading.Barrier(3)

    def create() -> None:
        try:
            with psycopg.connect(database_url, autocommit=True) as own:
                start.wait()
                ensure_vector_index(own, "m", 8)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=create) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []


def test_index_size_limit(conn: psycopg.Connection) -> None:
    with pytest.raises(ValueError, match="1-2000 dimensions"):
        ensure_vector_index(conn, "huge", 3072)


# ------------------------------------------------------------------------------ retrieve


def test_hybrid_hits_carry_source_details_and_both_ranks(
    conn: psycopg.Connection, embedder: HashingEmbedder
) -> None:
    hits = retrieve(conn, embedder, "when are refunds issued", k=2)
    top = hits[0]
    assert (top.filename, top.heading_path) == ("returns.md", ("Returns", "Refunds"))
    assert top.text == "Refunds are issued within 14 days of the return arriving."
    assert top.vector_rank == 1
    assert top.keyword_rank == 1
    assert top.score == pytest.approx(2 / 61)
    assert len(hits) == 2


def test_single_mode_uses_one_list(conn: psycopg.Connection, embedder: HashingEmbedder) -> None:
    vector_only = retrieve(conn, embedder, "refund", mode="vector")
    keyword_only = retrieve(conn, embedder, "refund", mode="keyword")
    assert all(h.keyword_rank is None and h.vector_rank for h in vector_only)
    assert all(h.vector_rank is None and h.keyword_rank for h in keyword_only)
    assert len(keyword_only) == 2  # only two chunks contain the word


def test_blank_questions_and_bad_limits(
    conn: psycopg.Connection, embedder: HashingEmbedder
) -> None:
    assert retrieve(conn, embedder, "   ") == []
    with pytest.raises(ValueError, match="k <= candidates"):
        retrieve(conn, embedder, "refund", k=30, candidates=20)
    with pytest.raises(ValueError, match="1 <= k"):
        retrieve(conn, embedder, "refund", k=0)
