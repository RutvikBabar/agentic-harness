"""Split parsed documents into overlapping chunks for embedding.

Target: ~800 tokens per chunk with ~100 tokens of overlap (PLAN.md section 8).
Tokens are estimated as characters / 4, which is close enough for sizing and needs no
tokenizer.

Markdown is heading-aware: a chunk prefers to start at a heading, and every chunk records
the heading path it falls under ("Setup > Windows"), so a retrieved chunk is never
context-free. Each chunk also records where it came from: line range, and page for PDFs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from harness.docs.parsers import ParsedDoc

CHARS_PER_TOKEN = 4
DEFAULT_MAX_TOKENS = 800
DEFAULT_OVERLAP_TOKENS = 100

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")


@dataclass
class Chunk:
    idx: int
    text: str
    start_line: int  # 1-based, within the page (or the whole file for non-PDFs)
    end_line: int
    page: int | None = None
    heading: str | None = None


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // CHARS_PER_TOKEN)


def _split_long_line(line: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Break one over-long line (minified code, PDF text without newlines) into windows."""
    pieces = []
    step = max(1, max_chars - overlap_chars)
    for start in range(0, len(line), step):
        pieces.append(line[start : start + max_chars])
        if start + max_chars >= len(line):
            break
    return pieces


def _chunk_lines(
    lines: list[str],
    *,
    heading_aware: bool,
    page: int | None,
    max_tokens: int,
    overlap_tokens: int,
) -> list[Chunk]:
    max_chars = max_tokens * CHARS_PER_TOKEN
    overlap_chars = overlap_tokens * CHARS_PER_TOKEN
    min_chars_before_heading_break = max_chars // 4

    # (line number, text, heading path in force at this line)
    units: list[tuple[int, str, str | None]] = []
    stack: list[tuple[int, str]] = []
    in_fence = False
    starts_at_heading: set[int] = set()
    for number, raw in enumerate(lines, start=1):
        if heading_aware:
            if _FENCE.match(raw):
                in_fence = not in_fence
            match = None if in_fence else _HEADING.match(raw)
            if match:
                level = len(match.group(1))
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, match.group(2).strip()))
                starts_at_heading.add(len(units))
        path = " > ".join(title for _, title in stack) if stack else None
        pieces = _split_long_line(raw, max_chars, overlap_chars) if len(raw) > max_chars else [raw]
        for piece in pieces:
            units.append((number, piece, path))

    chunks: list[Chunk] = []

    def emit(group: list[tuple[int, str, str | None]]) -> None:
        # Blank lines at either end are not content: keep them out of the line range.
        while group and not group[0][1].strip():
            group = group[1:]
        while group and not group[-1][1].strip():
            group = group[:-1]
        if not group:
            return
        text = "\n".join(piece for _, piece, _ in group).strip()
        heading = group[0][2]
        # A chunk that starts mid-section still says which section it belongs to.
        if heading and not _HEADING.match(group[0][1]):
            text = f"[Section: {heading}]\n{text}"
        chunks.append(Chunk(len(chunks), text, group[0][0], group[-1][0], page, heading))

    current: list[tuple[int, str, str | None]] = []
    size = 0
    for index, unit in enumerate(units):
        length = len(unit[1]) + 1
        at_heading = index in starts_at_heading
        if current and (
            size + length > max_chars or (at_heading and size >= min_chars_before_heading_break)
        ):
            emit(current)
            if at_heading:
                current, size = [], 0  # a new section starts clean, no overlap from the last one
            else:
                tail: list[tuple[int, str, str | None]] = []
                tail_size = 0
                for previous in reversed(current):
                    if tail_size + len(previous[1]) + 1 > overlap_chars:
                        break
                    tail.insert(0, previous)
                    tail_size += len(previous[1]) + 1
                current, size = tail, tail_size
        current.append(unit)
        size += length
    if current:
        emit(current)
    return chunks


def chunk_document(
    doc: ParsedDoc,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
) -> list[Chunk]:
    """Chunk every page of a document. Chunk indexes run across the whole document."""
    if overlap_tokens >= max_tokens:
        raise ValueError("overlap_tokens must be smaller than max_tokens")
    chunks: list[Chunk] = []
    for page in doc.pages:
        for chunk in _chunk_lines(
            page.text.split("\n"),
            heading_aware=doc.kind == "markdown",
            page=page.number,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
        ):
            chunk.idx = len(chunks)
            chunks.append(chunk)
    return chunks
