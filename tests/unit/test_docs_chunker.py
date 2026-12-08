from __future__ import annotations

import pytest

from harness.docs.chunker import chunk_document, estimate_tokens
from harness.docs.parsers import Page, ParsedDoc


def _doc(text: str, kind: str = "text") -> ParsedDoc:
    return ParsedDoc(kind, [Page(text, None)])


def test_short_document_is_one_chunk_with_its_line_range() -> None:
    chunks = chunk_document(_doc("line one\nline two\nline three"))

    assert len(chunks) == 1
    assert chunks[0].text == "line one\nline two\nline three"
    assert (chunks[0].idx, chunks[0].start_line, chunks[0].end_line) == (0, 1, 3)
    assert chunks[0].page is None and chunks[0].heading is None


def test_long_text_is_split_within_the_size_limit_and_overlaps() -> None:
    lines = [f"sentence number {n} of the long document" for n in range(400)]
    chunks = chunk_document(_doc("\n".join(lines)), max_tokens=200, overlap_tokens=40)

    assert len(chunks) > 5
    assert all(estimate_tokens(chunk.text) <= 200 for chunk in chunks)
    assert [chunk.idx for chunk in chunks] == list(range(len(chunks)))
    for before, after in zip(chunks, chunks[1:], strict=False):
        # The next chunk starts before the previous one ended: shared lines.
        assert after.start_line <= before.end_line
        assert after.start_line > before.start_line
    # Nothing is lost: every line appears in some chunk.
    joined = "\n".join(chunk.text for chunk in chunks)
    assert all(line in joined for line in lines)


def test_markdown_chunks_break_at_headings_and_record_the_heading_path() -> None:
    body = "\n".join(f"detail line {n} with some words in it" for n in range(30))
    text = f"# Guide\nintro\n## Install\n{body}\n## Usage\n{body}\n### Flags\n{body}"
    chunks = chunk_document(_doc(text, "markdown"), max_tokens=200, overlap_tokens=20)

    headings = [chunk.heading for chunk in chunks]
    assert "Guide > Install" in headings
    assert "Guide > Usage" in headings
    assert "Guide > Usage > Flags" in headings
    usage = next(chunk for chunk in chunks if chunk.text.startswith("## Usage"))
    assert "Install" not in usage.text  # a new section starts clean
    # A chunk that begins in the middle of a section says which section it is in.
    continued = [chunk for chunk in chunks if chunk.text.startswith("[Section: ")]
    assert continued and all(chunk.heading for chunk in continued)
    assert continued[0].text.startswith(f"[Section: {continued[0].heading}]\n")


def test_a_hash_inside_a_code_fence_is_not_a_heading() -> None:
    text = "# Real\ntext\n```\n# not a heading\n```\nmore"
    chunks = chunk_document(_doc(text, "markdown"))

    assert [chunk.heading for chunk in chunks] == ["Real"]


def test_plain_text_ignores_markdown_headings() -> None:
    chunks = chunk_document(_doc("# looks like a heading\nbody"))
    assert chunks[0].heading is None


def test_one_very_long_line_is_windowed() -> None:
    chunks = chunk_document(_doc("word " * 2000), max_tokens=100, overlap_tokens=10)

    assert len(chunks) > 10
    assert all(len(chunk.text) <= 400 for chunk in chunks)
    assert {(chunk.start_line, chunk.end_line) for chunk in chunks} == {(1, 1)}


def test_pdf_pages_keep_their_page_numbers_and_indexes_run_on() -> None:
    doc = ParsedDoc("text", [Page("first page text", 1), Page("third page text", 3)])
    chunks = chunk_document(doc)

    assert [(chunk.idx, chunk.page, chunk.text) for chunk in chunks] == [
        (0, 1, "first page text"),
        (1, 3, "third page text"),
    ]


def test_blank_document_gives_no_chunks() -> None:
    assert chunk_document(_doc("\n\n   \n")) == []


def test_overlap_must_be_smaller_than_the_chunk() -> None:
    with pytest.raises(ValueError, match="overlap_tokens"):
        chunk_document(_doc("x"), max_tokens=50, overlap_tokens=50)
