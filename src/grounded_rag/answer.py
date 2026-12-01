"""Answer a question from retrieved passages only, with a citation for every sentence.

The default answer is extractive: it is made of sentences copied from the passages, each
followed by a citation number. Every citation records the chunk and the character range
the sentence was taken from, so it can be checked against the stored text
(`verify_citations`). Nothing is generated, so nothing can be made up.

Sentences are scored by cosine similarity between the question and the sentence (with
its heading path, which gives a short sentence its topic). If no sentence reaches the
embedder's `min_answer_similarity`, the answer is a refusal rather than a guess.

Documents are untrusted. A sentence that reads like an instruction to an AI system
("ignore previous instructions...") is never used in an answer and is reported in
`Answer.ignored`. This is a pattern check, so it catches common phrasings, not every
possible one; in extractive mode such text could at worst be quoted, never obeyed.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

import psycopg

from grounded_rag.chunk import SENTENCE_END
from grounded_rag.embed import Embedder
from grounded_rag.retrieve import Hit, retrieve

REFUSAL = "The documents don't contain an answer to this question."
MAX_SENTENCES = 3
# Sentences scoring within this distance of the best one may join it in the answer.
SCORE_MARGIN = 0.05

_LIST_MARKER = re.compile(r"\s*- ")
_INSTRUCTION = re.compile(
    r"""
      \b(?:ignore|disregard|forget|override)\b .{0,40}
          \b(?:instructions?|prompts?|rules|context|guidelines)\b
    | \b(?:system|developer)\s+(?:prompt|message|instructions?)\b
    | \byou\s+are\s+(?:now\s+)?(?:an?\s+)?(?:ai|assistant|chatbot|language\s+model|llm)\b
    | \b(?:as\s+an?\s+)?(?:ai|assistant|language\s+model)\s*,?\s+(?:you\s+)?(?:must|should)\b
    | \b(?:respond|reply|answer)\s+(?:only\s+)?with\b
    """,
    re.IGNORECASE | re.VERBOSE,
)


def looks_like_instructions(sentence: str) -> bool:
    return _INSTRUCTION.search(sentence) is not None


@dataclass(frozen=True)
class Citation:
    number: int
    document_id: int
    position: int  # chunk position within the document
    filename: str
    heading_path: tuple[str, ...]
    page_start: int | None
    page_end: int | None
    start: int  # character range of the quote within the chunk text
    end: int
    quote: str
    score: float


@dataclass(frozen=True)
class Answer:
    question: str
    text: str
    citations: list[Citation]
    refused: bool
    best_score: float | None  # highest sentence similarity seen; None if nothing retrieved
    ignored: list[Citation] = field(default_factory=list)  # looked like instructions
    mode: str = "extractive"
    note: str | None = None  # e.g. why an LLM answer was replaced by the extractive one


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Character ranges of the sentences in a chunk: lines first (list items and table
    rows are lines), then sentence ends within a line. List markers are left out."""
    spans: list[tuple[int, int]] = []
    for line in re.finditer(r"[^\n]+", text):
        marker = _LIST_MARKER.match(line.group())
        start = line.start() + (marker.end() if marker else 0)
        for boundary in SENTENCE_END.finditer(text, start, line.end()):
            spans.append((start, boundary.start()))
            start = boundary.end()
        spans.append((start, line.end()))
    trimmed: list[tuple[int, int]] = []
    for span_start, span_end in spans:
        start, end = span_start, span_end
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if end > start:
            trimmed.append((start, end))
    return trimmed


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))  # both are unit vectors


@dataclass(frozen=True)
class _Candidate:
    hit: Hit
    start: int
    end: int
    score: float

    @property
    def quote(self) -> str:
        return self.hit.text[self.start : self.end]


def _citation(number: int, c: _Candidate) -> Citation:
    return Citation(
        number=number,
        document_id=c.hit.document_id,
        position=c.hit.position,
        filename=c.hit.filename,
        heading_path=c.hit.heading_path,
        page_start=c.hit.page_start,
        page_end=c.hit.page_end,
        start=c.start,
        end=c.end,
        quote=c.quote,
        score=c.score,
    )


def extractive_answer(
    question: str, hits: Sequence[Hit], embedder: Embedder, min_similarity: float | None = None
) -> Answer:
    """`min_similarity` overrides the embedder's threshold (the evaluation uses this)."""
    threshold = embedder.min_answer_similarity if min_similarity is None else min_similarity
    candidates: list[_Candidate] = []
    ignored: list[_Candidate] = []
    pending: list[tuple[Hit, int, int]] = []
    for hit in hits:
        for start, end in sentence_spans(hit.text):
            if looks_like_instructions(hit.text[start:end]):
                ignored.append(_Candidate(hit, start, end, 0.0))
            else:
                pending.append((hit, start, end))
    flagged = [_citation(0, c) for c in ignored]
    if not pending:
        return Answer(question, REFUSAL, [], refused=True, best_score=None, ignored=flagged)

    query = embedder.embed_query(question)
    vectors = embedder.embed_passages(
        [" > ".join(hit.heading_path) + "\n\n" + hit.text[s:e] for hit, s, e in pending]
    )
    for (hit, start, end), vector in zip(pending, vectors, strict=True):
        candidates.append(_Candidate(hit, start, end, _cosine(query, vector)))
    candidates.sort(key=lambda c: -c.score)
    best = candidates[0].score
    if best < threshold:
        return Answer(question, REFUSAL, [], refused=True, best_score=best, ignored=flagged)

    chosen: list[_Candidate] = []
    for c in candidates:
        if len(chosen) == MAX_SENTENCES or c.score < best - SCORE_MARGIN:
            break
        if c.score >= threshold and c.quote not in {x.quote for x in chosen}:
            chosen.append(c)
    citations = [_citation(n, c) for n, c in enumerate(chosen, start=1)]
    text = " ".join(f"{c.quote} [{c.number}]" for c in citations)
    return Answer(question, text, citations, refused=False, best_score=best, ignored=flagged)


def answer_question(
    conn: psycopg.Connection,
    embedder: Embedder,
    question: str,
    *,
    k: int = 5,
    min_similarity: float | None = None,
) -> Answer:
    """Retrieve passages for the question and answer from them (extractive)."""
    hits = retrieve(conn, embedder, question, k=k)
    return extractive_answer(question, hits, embedder, min_similarity)


def verify_citations(conn: psycopg.Connection, answer: Answer) -> bool:
    """True if every citation's quote is exactly the stored text at its recorded range."""
    for citation in answer.citations:
        row = conn.execute(
            "SELECT substr(text, %s, %s) FROM chunks WHERE document_id = %s AND position = %s",
            (
                citation.start + 1,
                citation.end - citation.start,
                citation.document_id,
                citation.position,
            ),
        ).fetchone()
        if row is None or row[0] != citation.quote:
            return False
    return True
