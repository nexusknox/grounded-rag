"""Split a parsed document into chunks for retrieval.

A chunk never crosses a heading: each one belongs to exactly one section and records the
path of headings above it ("Returns > Refunds"), so a retrieved passage can be shown and
cited with its context. Within a section, whole blocks are packed together up to a size
limit; only a block that is too big on its own is split, at sentence boundaries first,
then at word boundaries. A table that is too big is split by rows, and every piece
repeats the header row so it can still be read alone.

Sizes are counted in words, not model tokens, because the tokenizer belongs to the
embedding model and is chosen later. The default of 180 words stays well under the
512-token limit of common small embedding models (English averages roughly 1.3 tokens
per word); feature 4 checks real chunks against the real tokenizer.

There is no overlap between chunks. Each chunk carries its heading path, and chunks end
at block or sentence boundaries, so overlap would mostly store and embed text twice.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass

from grounded_rag.parse import Block

DEFAULT_MAX_WORDS = 180

# A sentence ends with . ! or ? followed by whitespace and an upper-case letter, digit,
# quote or bracket. Abbreviations such as "e.g. The" are split wrongly; that only moves a
# chunk boundary inside a block that was too long anyway.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


@dataclass(frozen=True)
class Chunk:
    index: int
    text: str
    heading_path: tuple[str, ...]
    block_start: int  # positions of the first and last block used, inclusive
    block_end: int
    page_start: int | None
    page_end: int | None

    @property
    def word_count(self) -> int:
        return len(self.text.split())

    def embedding_text(self) -> str:
        """What gets embedded: the headings give a short passage its topic."""
        if not self.heading_path:
            return self.text
        return " > ".join(self.heading_path) + "\n\n" + self.text


@dataclass(frozen=True)
class _Piece:
    text: str
    block: int
    page: int | None

    @property
    def words(self) -> int:
        return len(self.text.split())


def _split_words(text: str, max_words: int) -> list[str]:
    words = text.split()
    return [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]


def _split_text(text: str, max_words: int) -> list[str]:
    """Split prose into parts of at most max_words, preferring sentence boundaries."""
    if len(text.split()) <= max_words:
        return [text]
    parts: list[str] = []
    current: list[str] = []
    for sentence in _SENTENCE_END.split(text):
        if len(sentence.split()) > max_words:
            if current:
                parts.append(" ".join(current))
                current = []
            parts.extend(_split_words(sentence, max_words))
        elif len(" ".join([*current, sentence]).split()) > max_words:
            parts.append(" ".join(current))
            current = [sentence]
        else:
            current.append(sentence)
    if current:
        parts.append(" ".join(current))
    return parts


def _split_table(text: str, max_words: int) -> list[str]:
    """Split a table by rows; each part starts with the header row."""
    if len(text.split()) <= max_words:
        return [text]
    header, *rows = text.split("\n")
    room = max_words - len(header.split())
    if room <= 0 or not rows:  # the header alone is too big: treat the table as prose
        return _split_words(text, max_words)
    parts: list[str] = []
    current: list[str] = []
    for row in rows:
        if len(row.split()) > room:
            if current:
                parts.append("\n".join([header, *current]))
                current = []
            parts.extend(header + "\n" + part for part in _split_words(row, room))
        elif len(" ".join([*current, row]).split()) > room:
            parts.append("\n".join([header, *current]))
            current = [row]
        else:
            current.append(row)
    if current:
        parts.append("\n".join([header, *current]))
    return parts


def _render(block: Block) -> str:
    if block.kind == "list_item":
        return "  " * block.level + "- " + block.text
    return block.text


def _pieces(position: int, block: Block, max_words: int) -> list[_Piece]:
    text = _render(block)
    if block.kind == "table":
        parts = _split_table(text, max_words)
    elif block.kind == "list_item":
        indent = "  " * block.level + "- "
        parts = [indent + p for p in _split_text(block.text, max_words - 1)]
    else:
        parts = _split_text(text, max_words)
    return [_Piece(part, position, block.page) for part in parts]


def _sections(blocks: list[Block]) -> Iterator[tuple[tuple[str, ...], list[tuple[int, Block]]]]:
    """Group blocks under the heading path they sit beneath."""
    path: list[tuple[int, str]] = []
    body: list[tuple[int, Block]] = []
    for position, block in enumerate(blocks):
        if block.kind == "heading":
            if body:
                yield tuple(text for _, text in path), body
                body = []
            path = [(level, text) for level, text in path if level < block.level]
            path.append((block.level, block.text))
        else:
            body.append((position, block))
    if body:
        yield tuple(text for _, text in path), body


def chunk_blocks(blocks: list[Block], max_words: int = DEFAULT_MAX_WORDS) -> list[Chunk]:
    if max_words < 10:
        raise ValueError("max_words must be at least 10")
    chunks: list[Chunk] = []

    def emit(path: tuple[str, ...], pieces: list[_Piece]) -> None:
        pages = [p.page for p in pieces if p.page is not None]
        chunks.append(
            Chunk(
                index=len(chunks),
                text="\n".join(p.text for p in pieces),
                heading_path=path,
                block_start=pieces[0].block,
                block_end=pieces[-1].block,
                page_start=min(pages) if pages else None,
                page_end=max(pages) if pages else None,
            )
        )

    for path, body in _sections(blocks):
        current: list[_Piece] = []
        words = 0
        for position, block in body:
            for piece in _pieces(position, block, max_words):
                if current and words + piece.words > max_words:
                    emit(path, current)
                    current, words = [], 0
                current.append(piece)
                words += piece.words
        if current:
            emit(path, current)
    return chunks
