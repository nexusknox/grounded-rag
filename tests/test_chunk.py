"""Chunking: sections are never mixed, size limits hold, and nothing is lost or reordered."""

import itertools
import re

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from documents import make_docx, make_pdf
from grounded_rag.chunk import Chunk, chunk_blocks, count_words, section_limit
from grounded_rag.parse import Block, parse


def words(n: int, prefix: str = "w") -> str:
    return " ".join(f"{prefix}{i}" for i in range(n))


def test_chunks_follow_the_heading_structure() -> None:
    chunks = chunk_blocks(parse(make_docx(), "handbook.docx").blocks)
    assert [(c.heading_path, c.text) for c in chunks] == [
        (
            ("Refunds",),
            "Refunds are issued within 14 days.\n- Keep the receipt\n- Contact support\n"
            "Plan | Refund window\nBasic | 14 days",
        ),
        (("Refunds", "Shipping"), "Orders ship in two days."),
    ]
    assert chunks[1].embedding_text() == "Refunds > Shipping\n\nOrders ship in two days."


def test_a_chunk_never_spans_two_sections() -> None:
    blocks = [
        Block("heading", "A", 1),
        Block("paragraph", "one"),
        Block("heading", "B", 1),
        Block("paragraph", "two"),
    ]
    assert [(c.heading_path, c.text) for c in chunk_blocks(blocks)] == [
        (("A",), "one"),
        (("B",), "two"),
    ]


def test_heading_path_drops_deeper_headings_when_a_shallower_one_starts() -> None:
    blocks = [
        Block("heading", "Guide", 1),
        Block("heading", "Install", 2),
        Block("heading", "Linux", 3),
        Block("paragraph", "apt"),
        Block("heading", "Usage", 2),
        Block("paragraph", "run"),
    ]
    assert [c.heading_path for c in chunk_blocks(blocks)] == [
        ("Guide", "Install", "Linux"),
        ("Guide", "Usage"),
    ]


def test_text_before_any_heading_has_an_empty_path_and_empty_sections_make_no_chunk() -> None:
    blocks = [Block("paragraph", "intro"), Block("heading", "Empty", 1), Block("heading", "B", 1)]
    chunks = chunk_blocks(blocks)
    assert [(c.heading_path, c.text) for c in chunks] == [((), "intro")]
    assert chunks[0].embedding_text() == "intro"


def test_small_blocks_are_packed_up_to_the_limit() -> None:
    blocks = [Block("paragraph", words(6, f"p{i}-")) for i in range(5)]
    chunks = chunk_blocks(blocks, max_size=12)
    assert [c.word_count for c in chunks] == [12, 12, 6]
    assert [(c.block_start, c.block_end) for c in chunks] == [(0, 1), (2, 3), (4, 4)]


def test_a_long_paragraph_is_split_between_sentences() -> None:
    sentences = [f"Sentence {i} has exactly six words." for i in range(10)]
    chunks = chunk_blocks([Block("paragraph", " ".join(sentences))], max_size=20)
    assert all(c.word_count <= 20 for c in chunks)
    assert all(c.text.endswith(".") and c.text.startswith("Sentence") for c in chunks)
    assert " ".join(c.text for c in chunks) == " ".join(sentences)
    assert {(c.block_start, c.block_end) for c in chunks} == {(0, 0)}


def test_a_sentence_longer_than_the_limit_is_split_between_words() -> None:
    chunks = chunk_blocks([Block("paragraph", words(25))], max_size=10)
    assert [c.word_count for c in chunks] == [10, 10, 5]
    assert " ".join(c.text for c in chunks) == words(25)


def test_a_long_list_item_keeps_its_marker_in_every_part() -> None:
    chunks = chunk_blocks([Block("list_item", words(30), level=1)], max_size=10)
    assert len(chunks) > 1
    assert all(c.text.startswith("  - ") and c.word_count <= 10 for c in chunks)


def test_a_big_table_is_split_by_rows_and_every_part_repeats_the_header() -> None:
    header = "Plan | Window | Fee"
    rows = [f"Plan{i} | {i} days | {i} USD" for i in range(12)]
    chunks = chunk_blocks([Block("table", "\n".join([header, *rows]))], max_size=25)
    assert len(chunks) > 1
    assert all(c.text.split("\n")[0] == header for c in chunks)
    assert all(c.word_count <= 25 for c in chunks)
    assert [row for c in chunks for row in c.text.split("\n")[1:]] == rows


def test_pages_cover_every_block_in_the_chunk() -> None:
    pages = [["First page has five words."], ["Second page has five words."], ["Third page."]]
    chunks = chunk_blocks(parse(make_pdf(pages), "a.pdf").blocks, max_size=10)
    assert [(c.page_start, c.page_end) for c in chunks] == [(1, 2), (3, 3)]


def test_the_heading_path_comes_out_of_the_budget() -> None:
    blocks = [Block("heading", words(4, "h"), 1), Block("paragraph", words(30))]
    chunks = chunk_blocks(blocks, max_size=20)
    # "h0 h1 h2 h3" is 4 words, so the body gets 16 per chunk and embedding text fits 20.
    assert [c.word_count for c in chunks] == [16, 14]
    assert all(count_words(c.embedding_text()) <= 20 for c in chunks)


def test_a_very_long_heading_path_still_leaves_half_the_budget() -> None:
    blocks = [Block("heading", words(50, "h"), 1), Block("paragraph", words(30))]
    assert [c.word_count for c in chunk_blocks(blocks, max_size=20)] == [10, 10, 10]


def test_sizes_come_from_the_counter() -> None:
    def characters(text: str) -> int:
        return len(text.replace(" ", ""))

    chunks = chunk_blocks([Block("paragraph", "aaaa bbbb cccc dddd")], 10, characters)
    assert [c.text for c in chunks] == ["aaaa bbbb", "cccc dddd"]


def test_a_word_bigger_than_the_limit_is_cut() -> None:
    def characters(text: str) -> int:
        return len(text.replace(" ", ""))

    chunks = chunk_blocks([Block("paragraph", "x" * 25)], 10, characters)
    assert [c.text for c in chunks] == ["x" * 10, "x" * 10, "x" * 5]


def test_the_limit_must_be_usable() -> None:
    with pytest.raises(ValueError, match="at least 10"):
        chunk_blocks([Block("paragraph", "x")], max_size=9)


# ---------------------------------------------------------------- properties over random docs

_word = st.from_regex(r"[a-z]{1,8}[.]?", fullmatch=True)
_prose = st.lists(_word, min_size=1, max_size=60).map(" ".join)
_block = st.one_of(
    st.builds(Block, st.just("heading"), st.sampled_from(["A", "B", "C"]), st.integers(1, 3)),
    st.builds(Block, st.just("paragraph"), _prose),
    st.builds(Block, st.just("list_item"), _prose, st.integers(0, 2)),
)


def _path_at(blocks: list[Block], position: int) -> tuple[str, ...]:
    path: list[tuple[int, str]] = []
    for block in blocks[:position]:
        if block.kind == "heading":
            path = [(lvl, txt) for lvl, txt in path if lvl < block.level]
            path.append((block.level, block.text))
    return tuple(text for _, text in path)


@settings(max_examples=300, deadline=None)
@given(st.lists(_block, max_size=25), st.integers(10, 40))
def test_properties_hold_for_any_document(blocks: list[Block], max_size: int) -> None:
    chunks = chunk_blocks(blocks, max_size)
    body = [b for b in blocks if b.kind != "heading"]

    # 1. No chunk is empty or over its section's budget, so what gets embedded (heading
    #    path included) is within max_size whenever the path takes at most half of it.
    for c in chunks:
        assert 0 < c.word_count <= section_limit(c.heading_path, max_size)
        if count_words(" > ".join(c.heading_path)) <= max_size // 2:
            assert count_words(c.embedding_text()) <= max_size
    # 2. Every word of every non-heading block appears once, in order (list markers aside).
    chunk_words = [w for c in chunks for w in c.text.split() if w != "-"]
    assert chunk_words == [w for b in body for w in b.text.split()]
    # 3. Chunks are numbered in order and point at blocks in reading order.
    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert all(c.block_start <= c.block_end for c in chunks)
    assert all(a.block_end <= b.block_start for a, b in itertools.pairwise(chunks))
    # 4. Each chunk's heading path is the path at the blocks it was built from.
    for chunk in chunks:
        assert chunk.heading_path == _path_at(blocks, chunk.block_start)
        assert chunk.heading_path == _path_at(blocks, chunk.block_end)
        assert all(blocks[i].kind != "heading" for i in (chunk.block_start, chunk.block_end))


def test_chunk_is_a_plain_value() -> None:
    chunk = Chunk(0, "x y", ("A",), 1, 1, None, None)
    assert chunk.word_count == 2
    assert re.fullmatch(r"A\n\nx y", chunk.embedding_text())
