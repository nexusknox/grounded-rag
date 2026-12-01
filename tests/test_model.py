"""The real embedding model (BAAI/bge-small-en-v1.5 via fastembed).

These download the model, so they run only with GROUNDED_RAG_MODEL_TESTS=1; CI sets it.
"""

import json
import math
import os
from pathlib import Path

import psycopg
import pytest

from grounded_rag.answer import answer_question, verify_citations
from grounded_rag.chunk import chunk_blocks
from grounded_rag.embed import FastEmbedEmbedder
from grounded_rag.evaluate import evaluate, load_dataset
from grounded_rag.ingest import ingest
from grounded_rag.migrations import migrate
from grounded_rag.parse import Block
from grounded_rag.retrieve import retrieve
from grounded_rag.store import load_chunks, load_embeddings

pytestmark = pytest.mark.model

# Text that tokenizes badly: identifiers, URLs, numbers, accents, symbols and CJK all
# produce several tokens per word, so a word-based limit would overflow on them.
HARD_TEXT = (
    "Invoice INV-2024-000173 was re-issued via https://billing.example.com/v2/invoices"
    "?id=000173&ref=a9f3c2 for €1,234.56 (incl. 20% VAT). Café Zürich naïve façade. "
    "Error E_CONN_RESET at 0x7ffd5c3a; retry with --max-retries=5. 退款需要十四天。 "
    "sha256:9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08. "
)


@pytest.fixture(scope="module")
def model() -> FastEmbedEmbedder:
    return FastEmbedEmbedder()


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_vectors_have_the_model_size_and_unit_length(model: FastEmbedEmbedder) -> None:
    assert model.dimensions == 384
    (vector,) = model.embed_passages(["Refunds are issued within 14 days."])
    assert len(vector) == 384
    assert math.isclose(math.sqrt(sum(v * v for v in vector)), 1.0, rel_tol=1e-3)


def test_similar_meaning_scores_higher_without_shared_words(model: FastEmbedEmbedder) -> None:
    # The question shares no content word with the right answer; only meaning links them.
    query = model.embed_query("How long until I get my money back?")
    refunds, shipping, password = model.embed_passages(
        [
            "Refunds are issued within 14 days.",
            "Orders ship in two days.",
            "Passwords must be at least 12 characters.",
        ]
    )
    assert cosine(query, refunds) > max(cosine(query, shipping), cosine(query, password))


@pytest.mark.parametrize(
    "text",
    [
        "Refunds are issued within 14 days.",
        HARD_TEXT,
        "  spaces\tand\nnewlines  between words ",
    ],
)
def test_token_counts_add_up_across_words(model: FastEmbedEmbedder, text: str) -> None:
    # The chunker relies on this: size("a b") == size("a") + size("b").
    assert model.count(text) == sum(model.count(word) for word in text.split())


def test_every_chunk_fits_the_model_even_for_hard_text(model: FastEmbedEmbedder) -> None:
    blocks = [
        Block("heading", "Billing incident INV-2024-000173 — root cause & remediation", 1),
        Block("paragraph", HARD_TEXT * 12),
        Block(
            "table", "Field | Value\n" + "\n".join(f"id-{i:06d} | {HARD_TEXT}" for i in range(8))
        ),
        Block("list_item", HARD_TEXT * 4),
    ]
    chunks = chunk_blocks(blocks, model.chunk_size, model.count)
    assert len(chunks) > 3
    for chunk in chunks:
        assert model.count(chunk.embedding_text()) <= model.chunk_size
        assert model.count_with_special_tokens(chunk.embedding_text()) <= model.MAX_TOKENS
    # The same limit counted in words would have overflowed: that is why tokens are used.
    by_words = chunk_blocks(blocks, model.chunk_size)
    assert max(model.count(c.embedding_text()) for c in by_words) > model.chunk_size


def test_ingest_stores_model_vectors(database_url: str, model: FastEmbedEmbedder) -> None:
    migrate(database_url)
    data = b"# Returns\n\n## Refunds\n\nRefunds are issued within 14 days.\n"
    with psycopg.connect(database_url, autocommit=True) as conn:
        saved = ingest(conn, "returns.md", data, model)
        chunks = load_chunks(conn, saved.document_id)
        vectors = load_embeddings(conn, saved.document_id, model.model)
    assert [c.heading_path for c in chunks] == [("Returns", "Refunds")]
    assert [len(v) for v in vectors] == [384]


RETRIEVAL_DOCS = {
    "returns.md": b"# Returns\n\n## Refunds\n\nRefunds are issued within 14 days of the"
    b" return arriving.\n\n## Exchanges\n\nItems can be exchanged for a different size.\n",
    "shipping.md": b"# Shipping\n\nOrders ship in two days. Tracking numbers are emailed.\n",
    "billing.md": b"# Billing incidents\n\nInvoice INV-2024-000173 was charged twice.\n",
}


def test_hybrid_retrieval_covers_paraphrases_and_exact_ids(
    database_url: str, model: FastEmbedEmbedder
) -> None:
    migrate(database_url)
    with psycopg.connect(database_url, autocommit=True) as conn:
        for filename, data in RETRIEVAL_DOCS.items():
            ingest(conn, filename, data, model)
        # A paraphrase sharing no word with the answer: keyword search finds nothing,
        # the vector side finds it, and the hybrid result keeps it on top.
        paraphrase = "How long until I get my money back?"
        assert retrieve(conn, model, paraphrase, mode="keyword") == []
        top = retrieve(conn, model, paraphrase, k=1)[0]
        assert top.heading_path == ("Returns", "Refunds")
        # An exact identifier: keyword search pins it, so hybrid ranks it first.
        top = retrieve(conn, model, "INV-2024-000173", k=1)[0]
        assert (top.filename, top.keyword_rank) == ("billing.md", 1)


ANSWERABLE = [
    ("How long until I get my money back?", "Refunds are issued within 14 days"),
    ("Can I swap my item for another size?", "Items can be exchanged for a different size"),
    ("How quickly will my order be sent?", "Orders ship in two days"),
]
UNANSWERABLE = [
    "Who is the chief executive of the company?",
    "What is the office wifi password?",
    "Do you sell gift cards in Germany?",
]


def test_answers_cite_the_right_sentence_and_unrelated_questions_are_refused(
    database_url: str, model: FastEmbedEmbedder
) -> None:
    migrate(database_url)
    with psycopg.connect(database_url, autocommit=True) as conn:
        for filename, data in RETRIEVAL_DOCS.items():
            ingest(conn, filename, data, model)
        answers = {q: answer_question(conn, model, q) for q, _ in ANSWERABLE}
        refusals = {q: answer_question(conn, model, q) for q in UNANSWERABLE}
        assert all(verify_citations(conn, a) for a in answers.values())
    # Every score goes into the failure message as plain text (pytest shortens a dict),
    # so a failure says exactly where the threshold should move.
    report = f"threshold {model.min_answer_similarity}\n" + "\n".join(
        f"{a.best_score or float('nan'):.4f}  {'refused ' if a.refused else 'answered'}  {q}"
        for q, a in {**answers, **refusals}.items()
    )
    for question, expected in ANSWERABLE:
        answer = answers[question]
        assert not answer.refused, report
        assert answer.citations[0].quote.startswith(expected), report
    for question in UNANSWERABLE:
        assert refusals[question].refused, report


def test_evaluation_suite_meets_its_thresholds(database_url: str, model: FastEmbedEmbedder) -> None:
    """The full evaluation with the real model. The report is written where CI shows it
    (GROUNDED_RAG_EVAL_REPORT and the run summary), pass or fail."""
    root = Path(__file__).parent.parent
    migrate(database_url)
    with psycopg.connect(database_url, autocommit=True) as conn:
        report = evaluate(conn, model, load_dataset(root / "eval"))
    text = report.markdown()
    for variable in ("GROUNDED_RAG_EVAL_REPORT", "GITHUB_STEP_SUMMARY"):
        if path := os.environ.get(variable):
            with open(path, "a", encoding="utf-8") as out:
                out.write(text + "\n")
    thresholds = json.loads((root / "eval" / "thresholds.json").read_text())
    assert report.failures(thresholds) == [], text
