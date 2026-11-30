"""Build real PDF and DOCX files for tests, with reportlab and python-docx."""

import io
import zipfile

import docx
from pypdf import PdfReader, PdfWriter
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


def make_pdf(pages: list[list[str]]) -> bytes:
    """One page per entry; each string is drawn as a line, with a gap between strings."""
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    for lines in pages:
        y = 780
        for line in lines:
            pdf.drawString(72, y, line)
            y -= 48
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def make_blank_pdf() -> bytes:
    """A page with a drawing but no text, like a scan without a text layer."""
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    pdf.rect(72, 500, 200, 200, fill=1)
    pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def encrypt_pdf(data: bytes, password: str) -> bytes:
    writer = PdfWriter()
    for page in PdfReader(io.BytesIO(data)).pages:
        writer.add_page(page)
    writer.encrypt(password)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def make_docx() -> bytes:
    document = docx.Document()
    document.add_paragraph("Support handbook", style="Title")
    document.add_heading("Refunds", level=1)
    document.add_paragraph("Refunds are issued within   14 days.")
    document.add_paragraph("Keep the receipt", style="List Bullet")
    document.add_paragraph("Contact support", style="List Number")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Plan", "Refund window"
    table.cell(1, 0).text, table.cell(1, 1).text = "Basic", "14 days"
    document.add_heading("Shipping", level=2)
    document.add_paragraph("")  # empty paragraphs are skipped
    document.add_paragraph("Orders ship in two days.")
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def replace_in_docx(data: bytes, member: str, old: str, new: str) -> bytes:
    """A copy of the DOCX with text replaced inside one of its XML parts."""
    source = zipfile.ZipFile(io.BytesIO(data))
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as target:
        for item in source.infolist():
            content = source.read(item.filename)
            if item.filename == member:
                content = content.decode().replace(old, new, 1).encode()
            target.writestr(item, content)
    return out.getvalue()
