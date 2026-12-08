"""Turn a reference file into text. One function per format, one entry point: `parse_file`."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

MARKDOWN_EXTENSIONS = {".md", ".markdown"}
TEXT_EXTENSIONS = {".txt", ".rst", ".log", ".csv"}
CODE_EXTENSIONS = {
    ".py", ".js", ".ts", ".tsx", ".jsx", ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg",
    ".html", ".css", ".java", ".c", ".h", ".cpp", ".hpp", ".cs", ".go", ".rs", ".rb", ".php",
    ".sh", ".ps1", ".sql", ".r", ".kt", ".swift",
}  # fmt: skip
SUPPORTED_EXTENSIONS = MARKDOWN_EXTENSIONS | TEXT_EXTENSIONS | CODE_EXTENSIONS | {".pdf", ".docx"}
MAX_FILE_BYTES = 25 * 1024 * 1024


class ParseError(Exception):
    """The file could not be turned into text."""


@dataclass
class Page:
    text: str
    number: int | None  # 1-based page number for PDFs, None for everything else


@dataclass
class ParsedDoc:
    kind: str  # "markdown" (heading-aware chunking) or "text"
    pages: list[Page]

    def full_text(self) -> str:
        """Everything as one text, with `[page N]` markers for PDFs. Used by read_doc."""
        if len(self.pages) == 1 and self.pages[0].number is None:
            return self.pages[0].text
        return "\n".join(f"[page {page.number}]\n{page.text}" for page in self.pages)


def is_supported(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_EXTENSIONS


def _read_text(path: Path) -> str:
    data = path.read_bytes()
    if b"\x00" in data[:8192]:
        raise ParseError("looks like a binary file")
    return data.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")


def _parse_pdf(path: Path) -> ParsedDoc:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    if reader.is_encrypted:
        raise ParseError("PDF is password-protected")
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(Page(text, number))
    if not pages:
        raise ParseError("PDF has no extractable text (scanned images need OCR)")
    return ParsedDoc("text", pages)


def _parse_docx(path: Path) -> ParsedDoc:
    from docx import Document

    document = Document(str(path))
    lines: list[str] = []
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if not text:
            lines.append("")
            continue
        style = (paragraph.style.name if paragraph.style is not None else "") or ""
        if style.startswith("Heading "):
            level = style.removeprefix("Heading ").strip()
            hashes = "#" * int(level) if level.isdigit() else "#"
            lines.append(f"{hashes} {text}")
        elif style == "Title":
            lines.append(f"# {text}")
        else:
            lines.append(text)
    for table in document.tables:
        lines.append("")
        for row in table.rows:
            lines.append(" | ".join(cell.text.strip() for cell in row.cells))
    text = "\n".join(lines).strip()
    if not text:
        raise ParseError("document has no text")
    return ParsedDoc("markdown", [Page(text, None)])


def parse_file(path: Path) -> ParsedDoc:
    """Parse one supported file. Raises ParseError with a short reason on failure."""
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ParseError(f"unsupported file type {suffix or '(none)'}")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ParseError(f"file is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB")
    try:
        if suffix == ".pdf":
            return _parse_pdf(path)
        if suffix == ".docx":
            return _parse_docx(path)
        text = _read_text(path)
    except ParseError:
        raise
    except Exception as exc:  # noqa: BLE001 - one broken file must not stop the whole index
        raise ParseError(f"{type(exc).__name__}: {exc}") from exc
    if not text.strip():
        raise ParseError("file is empty")
    kind = "markdown" if suffix in MARKDOWN_EXTENSIONS else "text"
    return ParsedDoc(kind, [Page(text, None)])
