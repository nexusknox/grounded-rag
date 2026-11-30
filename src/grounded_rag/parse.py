"""Turn an uploaded file into an ordered list of text blocks.

Every format becomes the same structure, so the chunker never needs to know where a
document came from:

    heading    text, level 1-6
    paragraph  text
    list_item  text, level = nesting depth (0 = top)
    table      one block per table; one line per row, cells joined by " | "

Uploads are untrusted, so:

* the type is detected from the content, not the file name (a renamed file cannot pick
  its own parser);
* sizes are limited before parsing, including the uncompressed size of a DOCX, which is
  a ZIP archive and could otherwise expand to gigabytes;
* a DOCX whose XML declares a DTD is refused before parsing. Word never writes one, and
  a DTD is how XML entities are defined: python-docx does not resolve them, but tests
  showed it silently drops the text around them, so such files are refused outright;
* encrypted PDFs and documents with no extractable text are rejected with a reason.
"""

from __future__ import annotations

import hashlib
import io
import re
import unicodedata
import zipfile
from dataclasses import dataclass, field
from typing import Literal

import docx
from docx.table import Table
from docx.text.paragraph import Paragraph
from lxml.etree import XMLSyntaxError
from pypdf import PdfReader
from pypdf.errors import PdfReadError

BlockKind = Literal["heading", "paragraph", "list_item", "table"]
MediaType = Literal["application/pdf", "application/docx", "text/markdown"]

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_DOCX_UNCOMPRESSED_BYTES = 100 * 1024 * 1024
MAX_PDF_PAGES = 500

_WHITESPACE = re.compile(r"\s+")
_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_MD_LIST = re.compile(r"^(\s*)(?:[-*+]|\d+[.)])\s+(.*)$")
_MD_FENCE = re.compile(r"^\s*(```|~~~)")
_MD_TABLE_DIVIDER = re.compile(r"\s*\|?[\s:|-]+\|?\s*")
_DOCTYPE = re.compile(rb"<!DOCTYPE", re.IGNORECASE)
_DOCX_HEADING = re.compile(r"^(?:Heading|heading)\s*(\d)$")


class IngestError(Exception):
    """The upload cannot be turned into text; the message says why."""


@dataclass(frozen=True)
class Block:
    kind: BlockKind
    text: str
    level: int = 0
    page: int | None = None


@dataclass(frozen=True)
class ParsedDocument:
    media_type: MediaType
    title: str
    blocks: list[Block] = field(default_factory=list)

    @property
    def content_sha256(self) -> str:
        """Identifies the content: the same text and structure give the same hash,
        whatever the file name or how the file was saved."""
        digest = hashlib.sha256()
        for block in self.blocks:
            digest.update(f"{block.kind}\x1f{block.level}\x1f{block.text}\x1e".encode())
        return digest.hexdigest()


def clean(text: str) -> str:
    """NFC-normalised, with runs of whitespace collapsed to single spaces."""
    return _WHITESPACE.sub(" ", unicodedata.normalize("NFC", text)).strip()


def detect_type(data: bytes, filename: str) -> MediaType:
    if data.startswith(b"%PDF-"):
        return "application/pdf"
    if data.startswith(b"PK\x03\x04"):
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                if "word/document.xml" in archive.namelist():
                    return "application/docx"
        except zipfile.BadZipFile as exc:
            raise IngestError("the file looks like a ZIP archive but is damaged") from exc
        raise IngestError("ZIP archives other than .docx files are not supported")
    if filename.lower().endswith((".md", ".markdown", ".txt")):
        return "text/markdown"
    raise IngestError("unsupported file type; upload a PDF, a .docx or a Markdown file")


# ---------------------------------------------------------------------------- PDF


def _parse_pdf(data: bytes) -> list[Block]:
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise IngestError("the PDF is encrypted; upload an unprotected copy")
        if len(reader.pages) > MAX_PDF_PAGES:
            raise IngestError(
                f"the PDF has {len(reader.pages)} pages; the limit is {MAX_PDF_PAGES}"
            )
        blocks = []
        for number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            # PDFs have no reliable structure; blank lines are the best paragraph signal.
            for paragraph in re.split(r"\n\s*\n", text):
                if cleaned := clean(paragraph):
                    blocks.append(Block("paragraph", cleaned, page=number))
    except PdfReadError as exc:
        raise IngestError(f"the PDF could not be read: {exc}") from exc
    return blocks


# ---------------------------------------------------------------------------- DOCX


def _check_docx(data: bytes) -> None:
    """Refuse archives that expand too far, and XML parts that declare a DTD."""
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        entries = archive.infolist()
        total = sum(entry.file_size for entry in entries)
        if total > MAX_DOCX_UNCOMPRESSED_BYTES:
            raise IngestError(
                f"the .docx expands to {total} bytes; the limit is {MAX_DOCX_UNCOMPRESSED_BYTES}"
            )
        for entry in entries:
            is_xml = entry.filename.endswith((".xml", ".rels"))
            if is_xml and _DOCTYPE.search(archive.read(entry)):
                raise IngestError(
                    f"{entry.filename} in the .docx declares a DTD, which Word never writes"
                )


def _list_depth(numbering: object) -> int:
    """The w:ilvl nesting level of a numbered paragraph; 0 when it has none."""
    level = getattr(numbering, "ilvl", None)
    return int(level.val) if level is not None else 0


def _parse_docx(data: bytes) -> list[Block]:
    _check_docx(data)
    try:
        document = docx.Document(io.BytesIO(data))
    except XMLSyntaxError as exc:
        raise IngestError(f"the .docx contains invalid XML: {exc}") from exc
    except (KeyError, ValueError, zipfile.BadZipFile) as exc:
        raise IngestError(f"the .docx could not be read: {exc}") from exc

    blocks: list[Block] = []
    # Walk the body in document order: paragraphs and tables are interleaved.
    for item in document.iter_inner_content():
        if isinstance(item, Table):
            rows = [" | ".join(clean(cell.text) for cell in row.cells) for row in item.rows]
            if text := "\n".join(row for row in rows if row.strip(" |")):
                blocks.append(Block("table", text))
            continue
        if not isinstance(item, Paragraph) or not (text := clean(item.text)):
            continue
        style = item.style.name if item.style is not None else ""
        heading = _DOCX_HEADING.match(style or "")
        properties = item._p.pPr
        numbering = properties.numPr if properties is not None else None
        if style == "Title":
            blocks.append(Block("heading", text, level=1))
        elif heading:
            blocks.append(Block("heading", text, level=min(int(heading[1]), 6)))
        elif numbering is not None or (style or "").startswith("List"):
            blocks.append(Block("list_item", text, level=_list_depth(numbering)))
        else:
            blocks.append(Block("paragraph", text))
    return blocks


# ---------------------------------------------------------------------------- Markdown


class _MarkdownReader:
    """Line-by-line Markdown to blocks: headings, paragraphs, lists, tables, code fences."""

    def __init__(self) -> None:
        self.blocks: list[Block] = []
        self._paragraph: list[str] = []
        self._table: list[str] = []
        self._fence: list[str] | None = None

    def read(self, source: str) -> list[Block]:
        for line in source.splitlines():
            if self._fence is not None:
                self._in_fence(line)
            else:
                self._line(line)
        self._flush()
        if self._fence:  # an unclosed fence still holds text
            self.blocks.append(Block("paragraph", "\n".join(self._fence).strip()))
        return self.blocks

    def _in_fence(self, line: str) -> None:
        """Inside a code block: keep the text, ignore Markdown syntax."""
        assert self._fence is not None  # noqa: S101 - only called inside a fence
        if not _MD_FENCE.match(line):
            self._fence.append(line)
            return
        if code := "\n".join(self._fence).strip():
            self.blocks.append(Block("paragraph", code))
        self._fence = None

    def _line(self, line: str) -> None:
        if _MD_FENCE.match(line):
            self._flush()
            self._fence = []
        elif heading := _MD_HEADING.match(line):
            self._add(Block("heading", clean(heading[2]), level=len(heading[1])))
        elif item := _MD_LIST.match(line):
            depth = len(item[1].expandtabs(4)) // 2
            self._add(Block("list_item", clean(item[2]), level=depth))
        elif line.lstrip().startswith("|"):
            if self._paragraph:
                self._flush()
            self._table.append(line)
        elif not line.strip():
            self._flush()
        else:
            if self._table:
                self._flush()
            self._paragraph.append(line)

    def _add(self, block: Block) -> None:
        self._flush()
        if block.text:
            self.blocks.append(block)

    def _flush(self) -> None:
        if self._paragraph and (text := clean(" ".join(self._paragraph))):
            self.blocks.append(Block("paragraph", text))
        self._paragraph.clear()
        if self._table:
            rows = [
                " | ".join(clean(cell) for cell in row.strip().strip("|").split("|"))
                for row in self._table
                if not _MD_TABLE_DIVIDER.fullmatch(row)
            ]
            self.blocks.append(Block("table", "\n".join(rows)))
        self._table.clear()


def _parse_markdown(data: bytes) -> list[Block]:
    try:
        source = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise IngestError("the text file is not UTF-8") from exc
    return _MarkdownReader().read(source)


# ---------------------------------------------------------------------------- entry point


def parse(data: bytes, filename: str) -> ParsedDocument:
    if not data:
        raise IngestError("the file is empty")
    if len(data) > MAX_UPLOAD_BYTES:
        raise IngestError(f"the file is {len(data)} bytes; the limit is {MAX_UPLOAD_BYTES}")
    media_type = detect_type(data, filename)
    parser = {
        "application/pdf": _parse_pdf,
        "application/docx": _parse_docx,
        "text/markdown": _parse_markdown,
    }[media_type]
    blocks = parser(data)
    if not blocks:
        hint = (
            " (it may be a scanned document without a text layer)"
            if media_type.endswith("pdf")
            else ""
        )
        raise IngestError(f"no text could be extracted{hint}")
    title = next((b.text for b in blocks if b.kind == "heading"), None) or display_name(filename)
    return ParsedDocument(media_type=media_type, title=title[:300], blocks=blocks)


def display_name(filename: str) -> str:
    """The file's base name, without directories or control characters, at most 255 long."""
    base = re.split(r"[\\/]", filename)[-1]
    base = "".join(ch for ch in base if unicodedata.category(ch)[0] != "C").strip()
    return (base or "untitled")[:255]
