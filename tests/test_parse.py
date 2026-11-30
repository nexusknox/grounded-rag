"""Parsing uploads into blocks, and refusing the ones that can't or shouldn't be parsed."""

import io
import zipfile
from pathlib import Path
from textwrap import dedent

import pytest

from documents import encrypt_pdf, make_blank_pdf, make_docx, make_pdf, replace_in_docx
from grounded_rag import parse as parse_module
from grounded_rag.parse import Block, IngestError, display_name, parse

# ---------------------------------------------------------------------------- DOCX


def test_docx_keeps_headings_lists_and_tables_in_order() -> None:
    parsed = parse(make_docx(), "handbook.docx")
    assert parsed.media_type == "application/docx"
    assert parsed.title == "Support handbook"
    assert parsed.blocks == [
        Block("heading", "Support handbook", level=1),
        Block("heading", "Refunds", level=1),
        Block("paragraph", "Refunds are issued within 14 days."),
        Block("list_item", "Keep the receipt"),
        Block("list_item", "Contact support"),
        Block("table", "Plan | Refund window\nBasic | 14 days"),
        Block("heading", "Shipping", level=2),
        Block("paragraph", "Orders ship in two days."),
    ]


def test_docx_external_entities_are_not_resolved(tmp_path: Path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP-SECRET-VALUE")
    original = make_docx()
    declared = replace_in_docx(
        original,
        "word/document.xml",
        "?>",
        f'?><!DOCTYPE d [<!ENTITY x SYSTEM "{secret.as_uri()}">]>',
    )
    hostile = replace_in_docx(declared, "word/document.xml", "Orders ship", "&x; Orders ship")
    with pytest.raises(IngestError, match=r"word/document\.xml in the \.docx declares a DTD"):
        parse(hostile, "hostile.docx")


def test_docx_entity_without_a_dtd_is_invalid_xml() -> None:
    broken = replace_in_docx(make_docx(), "word/document.xml", "Orders ship", "&x; Orders ship")
    with pytest.raises(IngestError, match="invalid XML"):
        parse(broken, "broken.docx")


def test_docx_that_expands_too_far_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(parse_module, "MAX_DOCX_UNCOMPRESSED_BYTES", 1000)
    with pytest.raises(IngestError, match=r"expands to \d+ bytes; the limit is 1000"):
        parse(make_docx(), "big.docx")


# ---------------------------------------------------------------------------- PDF


def test_pdf_text_with_page_numbers() -> None:
    data = make_pdf([["Refund policy", "Refunds take 14 days."], ["Shipping takes two days."]])
    parsed = parse(data, "policy.pdf")
    assert parsed.media_type == "application/pdf"
    assert parsed.title == "policy.pdf"  # PDFs carry no reliable headings
    by_page = {(b.page, b.text) for b in parsed.blocks}
    assert any(page == 1 and "Refunds take 14 days." in text for page, text in by_page)
    assert any(page == 2 and "Shipping takes two days." in text for page, text in by_page)
    assert all(b.kind == "paragraph" for b in parsed.blocks)


def test_encrypted_pdf_is_refused() -> None:
    with pytest.raises(IngestError, match="encrypted"):
        parse(encrypt_pdf(make_pdf([["secret"]]), password="test-only"), "locked.pdf")


def test_pdf_without_text_suggests_it_is_a_scan() -> None:
    with pytest.raises(IngestError, match="scanned document without a text layer"):
        parse(make_blank_pdf(), "scan.pdf")


def test_too_many_pdf_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(parse_module, "MAX_PDF_PAGES", 1)
    with pytest.raises(IngestError, match="has 2 pages; the limit is 1"):
        parse(make_pdf([["a"], ["b"]]), "long.pdf")


# ---------------------------------------------------------------------------- Markdown


def test_markdown_structure() -> None:
    source = dedent("""\
        # Support handbook #

        Refunds are issued
        within 14 days.

        ## Steps
        - Keep the receipt
          - Photograph it
        1. Contact support

        | Plan | Window |
        |------|:------:|
        | Basic | 14 days |

        ```
        # not a heading
        ```
        Trailing text
        """)
    blocks = parse(source.encode(), "notes.md").blocks
    assert blocks == [
        Block("heading", "Support handbook", level=1),
        Block("paragraph", "Refunds are issued within 14 days."),
        Block("heading", "Steps", level=2),
        Block("list_item", "Keep the receipt", level=0),
        Block("list_item", "Photograph it", level=1),
        Block("list_item", "Contact support", level=0),
        Block("table", "Plan | Window\nBasic | 14 days"),
        Block("paragraph", "# not a heading"),
        Block("paragraph", "Trailing text"),
    ]


def test_markdown_must_be_utf8() -> None:
    with pytest.raises(IngestError, match="not UTF-8"):
        parse("caf\u00e9".encode("latin-1"), "notes.md")


def test_markdown_byte_order_mark_is_ignored() -> None:
    assert parse(b"\xef\xbb\xbf# Title", "notes.md").title == "Title"


# ---------------------------------------------------------------------------- type, size, identity


def test_type_comes_from_content_not_the_name() -> None:
    assert parse(make_pdf([["Hello"]]), "renamed.md").media_type == "application/pdf"
    with pytest.raises(IngestError, match="unsupported file type"):
        parse(b"\x89PNG\r\n\x1a\nrest", "picture.pdf")


def test_zip_archives_that_are_not_docx() -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("notes.txt", "hello")
    with pytest.raises(IngestError, match=r"other than \.docx"):
        parse(buffer.getvalue(), "archive.docx")
    with pytest.raises(IngestError, match="damaged"):
        parse(b"PK\x03\x04garbage", "broken.docx")


def test_empty_and_oversized_files(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(IngestError, match="empty"):
        parse(b"", "empty.md")
    monkeypatch.setattr(parse_module, "MAX_UPLOAD_BYTES", 10)
    with pytest.raises(IngestError, match="the limit is 10"):
        parse(b"# twelve bytes", "notes.md")


def test_same_content_same_hash_whatever_the_file_name() -> None:
    first = parse(b"# Title\n\nBody text.", "a.md")
    second = parse(b"#   Title\n\nBody    text.\n", "b.md")
    changed = parse(b"# Title\n\n- Body text.", "c.md")
    assert first.content_sha256 == second.content_sha256
    assert first.content_sha256 != changed.content_sha256


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("../../etc/passwd", "passwd"),
        ("C:\\Users\\me\\report.pdf", "report.pdf"),
        ("bad\x00name\x1b[2J.md", "badname[2J.md"),
        ("", "untitled"),
        ("x" * 300, "x" * 255),
    ],
)
def test_display_name(given: str, expected: str) -> None:
    assert display_name(given) == expected
