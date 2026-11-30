"""Split a parsed document into chunks for retrieval.

A chunk never crosses a heading: each one belongs to exactly one section and records the
path of headings above it ("Returns > Refunds"), so a retrieved passage can be shown and
cited with its context. Within a section, whole blocks are packed together up to a size
limit; only a block that is too big on its own is split, at sentence boundaries first,
then at word boundaries. A table that is too big is split by rows, and every piece
repeats the header row so it can still be read alone.

Size is measured by a counting function. By default it counts words; ingestion passes
the embedding model's own token counter, so the limit is exact for that model. The
heading path is embedded together with the chunk, so its size is taken out of each
section's budget: what is sent to the model always fits, unless a heading path alone is
longer than half the budget (then the body still gets half).

Sizes are assumed to add up: the size of "a b" is the size of "a" plus the size of "b".
That is exact for word counts and for WordPiece/BPE tokenizers without special tokens,
which split on whitespace first; a test checks it against the real tokenizer.

There is no overlap between chunks. Each chunk carries its heading path, and chunks end
at block or sentence boundaries, so overlap would mostly store and embed text twice.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from grounded_rag.parse import Block

Counter = Callable[[str], int]


def count_words(text: str) -> int:
    return len(text.split())


DEFAULT_MAX_SIZE = 180  # in words, the default unit
MIN_MAX_SIZE = 10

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
        return _path_prefix(self.heading_path) + self.text


@dataclass(frozen=True)
class _Piece:
    text: str
    size: int
    block: int
    page: int | None


def _path_prefix(path: tuple[str, ...]) -> str:
    return " > ".join(path) + "\n\n" if path else ""


class _Splitter:
    """Splits one section's blocks into pieces no bigger than `limit`."""

    def __init__(self, limit: int, count: Counter) -> None:
        self.limit = limit
        self.count = count

    def words(self, text: str, limit: int) -> list[str]:
        parts: list[str] = []
        current: list[str] = []
        size = 0
        for word in text.split():
            n = self.count(word)
            if n > limit:  # one "word" bigger than the limit (a long URL or encoded blob)
                if current:
                    parts.append(" ".join(current))
                    current, size = [], 0
                parts.extend(word[i : i + limit] for i in range(0, len(word), limit))
                continue
            if current and size + n > limit:
                parts.append(" ".join(current))
                current, size = [], 0
            current.append(word)
            size += n
        if current:
            parts.append(" ".join(current))
        return parts

    def prose(self, text: str, limit: int) -> list[str]:
        """Split prose into parts within `limit`, preferring sentence boundaries."""
        if self.count(text) <= limit:
            return [text]
        parts: list[str] = []
        current: list[str] = []
        size = 0
        for sentence in _SENTENCE_END.split(text):
            n = self.count(sentence)
            if n > limit:
                if current:
                    parts.append(" ".join(current))
                    current, size = [], 0
                parts.extend(self.words(sentence, limit))
            elif current and size + n > limit:
                parts.append(" ".join(current))
                current, size = [sentence], n
            else:
                current.append(sentence)
                size += n
        if current:
            parts.append(" ".join(current))
        return parts

    def table(self, text: str) -> list[str]:
        """Split a table by rows; each part starts with the header row."""
        if self.count(text) <= self.limit:
            return [text]
        header, *rows = text.split("\n")
        room = self.limit - self.count(header)
        if room < 1 or not rows:  # the header alone is too big: treat the table as prose
            return self.words(text, self.limit)
        parts: list[str] = []
        current: list[str] = []
        size = 0
        for row in rows:
            n = self.count(row)
            if n > room:
                if current:
                    parts.append("\n".join([header, *current]))
                    current, size = [], 0
                parts.extend(header + "\n" + part for part in self.words(row, room))
            elif current and size + n > room:
                parts.append("\n".join([header, *current]))
                current, size = [row], n
            else:
                current.append(row)
                size += n
        if current:
            parts.append("\n".join([header, *current]))
        return parts

    def pieces(self, position: int, block: Block) -> list[_Piece]:
        if block.kind == "table":
            parts = self.table(block.text)
        elif block.kind == "list_item":
            marker = "  " * block.level + "- "
            room = self.limit - self.count(marker)
            parts = [marker + part for part in self.prose(block.text, room)]
        else:
            parts = self.prose(block.text, self.limit)
        return [_Piece(part, self.count(part), position, block.page) for part in parts]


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


def section_limit(path: tuple[str, ...], max_size: int, count: Counter = count_words) -> int:
    """The body budget for a section: max_size minus its heading path, at least half."""
    return max(max_size - count(_path_prefix(path)), max_size // 2)


def chunk_blocks(
    blocks: list[Block], max_size: int = DEFAULT_MAX_SIZE, count: Counter = count_words
) -> list[Chunk]:
    if max_size < MIN_MAX_SIZE:
        raise ValueError(f"max_size must be at least {MIN_MAX_SIZE}")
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
        splitter = _Splitter(section_limit(path, max_size, count), count)
        current: list[_Piece] = []
        size = 0
        for position, block in body:
            for piece in splitter.pieces(position, block):
                if current and size + piece.size > splitter.limit:
                    emit(path, current)
                    current, size = [], 0
                current.append(piece)
                size += piece.size
        if current:
            emit(path, current)
    return chunks
