from __future__ import annotations

from pathlib import Path

import pytest
from docx import Document

from harness.docs.parsers import ParseError, is_supported, parse_file
from tests.fixtures.make_pdf import write_pdf


def test_markdown_and_text_kinds(tmp_path: Path) -> None:
    md = tmp_path / "a.md"
    md.write_bytes(b"# Title\r\nbody\r\n")
    code = tmp_path / "b.py"
    code.write_text("print('hi')\n", encoding="utf-8")

    parsed = parse_file(md)
    assert parsed.kind == "markdown"
    assert parsed.pages[0].text == "# Title\nbody\n"  # line endings normalised
    assert parsed.pages[0].number is None
    assert parse_file(code).kind == "text"


def test_pdf_is_parsed_page_by_page(tmp_path: Path) -> None:
    pdf = write_pdf(tmp_path / "manual.pdf", ["Alpha line\nSecond line", "Beta (page) two"])

    parsed = parse_file(pdf)

    assert parsed.kind == "text"
    assert [page.number for page in parsed.pages] == [1, 2]
    assert "Alpha line" in parsed.pages[0].text and "Second line" in parsed.pages[0].text
    assert "Beta (page) two" in parsed.pages[1].text
    full = parsed.full_text()
    assert full.startswith("[page 1]\n") and "[page 2]\n" in full


def test_pdf_without_text_is_an_error(tmp_path: Path) -> None:
    pdf = write_pdf(tmp_path / "blank.pdf", [""])
    with pytest.raises(ParseError, match="no extractable text"):
        parse_file(pdf)


def test_docx_headings_become_markdown_and_tables_are_kept(tmp_path: Path) -> None:
    document = Document()
    document.add_heading("Handbook", level=1)
    document.add_paragraph("Welcome text.")
    document.add_heading("Leave", level=2)
    document.add_paragraph("Twenty days.")
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Grade"
    table.rows[0].cells[1].text = "Band 4"
    path = tmp_path / "handbook.docx"
    document.save(str(path))

    parsed = parse_file(path)

    assert parsed.kind == "markdown"
    text = parsed.pages[0].text
    assert "# Handbook" in text and "## Leave" in text
    assert "Twenty days." in text and "Grade | Band 4" in text


def test_broken_files_raise_parse_errors_not_crashes(tmp_path: Path) -> None:
    empty = tmp_path / "empty.md"
    empty.write_text("  \n", encoding="utf-8")
    binary = tmp_path / "blob.txt"
    binary.write_bytes(b"\x00\x01\x02binary")
    bad_pdf = tmp_path / "bad.pdf"
    bad_pdf.write_bytes(b"this is not a pdf")
    bad_docx = tmp_path / "bad.docx"
    bad_docx.write_bytes(b"this is not a docx")
    image = tmp_path / "photo.png"
    image.write_bytes(b"\x89PNG")

    with pytest.raises(ParseError, match="empty"):
        parse_file(empty)
    with pytest.raises(ParseError, match="binary"):
        parse_file(binary)
    with pytest.raises(ParseError):
        parse_file(bad_pdf)
    with pytest.raises(ParseError):
        parse_file(bad_docx)
    with pytest.raises(ParseError, match="unsupported"):
        parse_file(image)
    assert not is_supported(image)
    assert is_supported(Path("NOTES.MD"))
