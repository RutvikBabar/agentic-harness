from __future__ import annotations

from pathlib import Path

import pytest

from harness.docs.embeddings import HashEmbedder, get_embedder
from harness.docs.index import DocsError, DocsIndex
from tests.fixtures.make_pdf import write_pdf


class CountingEmbedder(HashEmbedder):
    """HashEmbedder that counts how many chunks it was asked to embed."""

    def __init__(self, name: str = "hash") -> None:
        self.name = name
        self.embedded = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.embedded += len(texts)
        return super().embed_documents(texts)


@pytest.fixture
def docs(tmp_path: Path) -> Path:
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "tea.md").write_text(
        "# Tea\n\nDarjeeling is grown in the Himalayan foothills.\n", encoding="utf-8"
    )
    (folder / "sub").mkdir()
    (folder / "sub" / "coffee.txt").write_text(
        "Arabica beans prefer high altitude and shade.\n", encoding="utf-8"
    )
    write_pdf(
        folder / "manual.pdf",
        ["The warranty lasts 24 months.", "The zorblax valve needs oiling every spring."],
    )
    return folder


@pytest.fixture
def embedder() -> CountingEmbedder:
    return CountingEmbedder()


@pytest.fixture
def index(docs: Path, tmp_path: Path, embedder: CountingEmbedder) -> DocsIndex:
    return DocsIndex(docs, tmp_path / "chroma", embedder)


def test_sync_indexes_every_supported_file(index: DocsIndex) -> None:
    stats = index.sync()

    assert stats["indexed"] == ["manual.pdf", "sub/coffee.txt", "tea.md"]
    assert stats["errors"] == {} and stats["removed"] == [] and stats["unchanged"] == 0
    assert stats["total_files"] == 3
    assert stats["total_chunks"] == stats["chunks_added"] == 4  # the PDF has two pages
    assert {doc["path"]: doc["indexed"] for doc in index.list_docs()} == {
        "manual.pdf": True,
        "sub/coffee.txt": True,
        "tea.md": True,
    }


def test_search_returns_the_source_path_and_location(index: DocsIndex) -> None:
    index.sync()

    top = index.search("how often does the zorblax valve need oiling", k=2)[0]
    assert top["path"] == "manual.pdf"
    assert top["location"] == "page 2, lines 1-1"
    assert "zorblax" in top["text"]
    assert 0 < top["score"] <= 1

    tea = index.search("Darjeeling Himalayan foothills", k=1)[0]
    assert (tea["path"], tea["location"], tea["heading"]) == ("tea.md", "lines 1-3", "Tea")


def test_search_edge_cases(index: DocsIndex) -> None:
    assert index.search("anything") == []  # nothing indexed yet
    index.sync()
    assert index.search("   ") == []
    assert len(index.search("tea", k=100)) == 4  # k is capped by what exists


def test_search_output_stays_within_the_text_budget(tmp_path: Path) -> None:
    folder = tmp_path / "docs"
    folder.mkdir()
    for n in range(6):
        body = "\n".join(f"budget filler line {i} in file {n}" for i in range(300))
        (folder / f"big{n}.txt").write_text(body, encoding="utf-8")
    index = DocsIndex(folder, tmp_path / "chroma", HashEmbedder())
    index.sync()

    hits = index.search("budget filler line", k=10)

    assert hits
    assert sum(len(hit["text"]) for hit in hits) <= 8000 + 50 * len(hits)


def test_unchanged_files_are_not_embedded_again(
    index: DocsIndex, embedder: CountingEmbedder
) -> None:
    index.sync()
    first = embedder.embedded

    stats = index.sync()

    assert stats["indexed"] == [] and stats["unchanged"] == 3
    assert embedder.embedded == first


def test_changed_file_is_reindexed_and_old_chunks_are_gone(
    index: DocsIndex, docs: Path, embedder: CountingEmbedder
) -> None:
    index.sync()
    before = embedder.embedded
    (docs / "tea.md").write_text("# Tea\n\nAssam is a malty black tea.\n", encoding="utf-8")

    stats = index.sync()

    assert stats["indexed"] == ["tea.md"] and stats["unchanged"] == 2
    assert embedder.embedded == before + 1
    texts = " ".join(hit["text"] for hit in index.search("tea", k=10))
    assert "Assam" in texts and "Darjeeling" not in texts
    assert stats["total_chunks"] == 4


def test_deleted_file_is_removed_from_the_index(index: DocsIndex, docs: Path) -> None:
    index.sync()
    (docs / "manual.pdf").unlink()

    stats = index.sync()

    assert stats["removed"] == ["manual.pdf"]
    assert stats["total_files"] == 2 and stats["total_chunks"] == 2
    assert all(hit["path"] != "manual.pdf" for hit in index.search("zorblax valve", k=10))


def test_one_broken_file_does_not_stop_the_rest(index: DocsIndex, docs: Path) -> None:
    (docs / "broken.pdf").write_bytes(b"not a pdf at all")
    (docs / "empty.md").write_text("", encoding="utf-8")

    stats = index.sync()

    assert set(stats["errors"]) == {"broken.pdf", "empty.md"}
    assert stats["indexed"] == ["manual.pdf", "sub/coffee.txt", "tea.md"]
    listing = {doc["path"]: doc["indexed"] for doc in index.list_docs()}
    assert listing["broken.pdf"] is False and listing["tea.md"] is True


def test_hidden_and_unsupported_files_are_ignored(index: DocsIndex, docs: Path) -> None:
    (docs / ".secret.md").write_text("hidden", encoding="utf-8")
    (docs / ".git").mkdir()
    (docs / ".git" / "config.txt").write_text("hidden", encoding="utf-8")
    (docs / "photo.png").write_bytes(b"\x89PNG")

    assert sorted(index.scan()) == ["manual.pdf", "sub/coffee.txt", "tea.md"]


def test_missing_docs_folder_is_an_empty_index(tmp_path: Path) -> None:
    index = DocsIndex(tmp_path / "nope", tmp_path / "chroma", HashEmbedder())

    assert index.sync()["total_files"] == 0
    assert index.list_docs() == [] and index.search("x") == []


def test_index_survives_a_restart(docs: Path, tmp_path: Path) -> None:
    DocsIndex(docs, tmp_path / "chroma", HashEmbedder()).sync()

    reopened = DocsIndex(docs, tmp_path / "chroma", HashEmbedder())

    assert reopened.search("zorblax valve", k=1)[0]["path"] == "manual.pdf"
    assert reopened.sync()["unchanged"] == 3


def test_changing_the_embedding_model_rebuilds_the_index(docs: Path, tmp_path: Path) -> None:
    DocsIndex(docs, tmp_path / "chroma", CountingEmbedder("model-a")).sync()

    other = CountingEmbedder("model-b")
    index = DocsIndex(docs, tmp_path / "chroma", other)

    assert index.collection().count() == 0  # vectors from model-a were dropped
    assert index.sync()["indexed"] == ["manual.pdf", "sub/coffee.txt", "tea.md"]
    assert other.embedded == 4


# --------------------------------------------------------------------- read_doc


def test_read_doc_returns_line_ranges(index: DocsIndex, docs: Path) -> None:
    (docs / "long.txt").write_text("\n".join(f"row {n}" for n in range(1, 501)), encoding="utf-8")

    whole = index.read_doc("tea.md")
    assert whole.startswith("tea.md (lines 1-4 of 4)\n# Tea")
    assert "[more:" not in whole

    part = index.read_doc("long.txt", start=10, end=12)
    assert part == (
        "long.txt (lines 10-12 of 500)\nrow 10\nrow 11\nrow 12\n[more: call read_doc with start=13]"
    )

    capped = index.read_doc("long.txt")
    assert capped.startswith("long.txt (lines 1-200 of 500)")
    assert "row 200\n" in capped and "row 201" not in capped

    pdf = index.read_doc("manual.pdf")
    assert "[page 1]" in pdf and "[page 2]" in pdf and "zorblax" in pdf
    # Windows-style separators are accepted for files inside the docs folder.
    assert "Arabica" in index.read_doc("sub\\coffee.txt")


def test_read_doc_refuses_bad_ranges(index: DocsIndex) -> None:
    with pytest.raises(DocsError, match="only 4 lines"):
        index.read_doc("tea.md", start=99)
    with pytest.raises(DocsError, match="must not be before"):
        index.read_doc("tea.md", start=3, end=1)


@pytest.mark.parametrize(
    ("path", "message"),
    [
        ("../secret.md", "'..' is not allowed"),
        ("sub/../../secret.md", "'..' is not allowed"),
        ("/etc/passwd.md", "Absolute paths"),
        ("C:/Windows/win.ini", "Absolute paths"),
        ("C:\\Windows\\notes.txt", "Absolute paths"),
        ("", "empty"),
        (".hidden.md", "Hidden files"),
        ("missing.md", "not found"),
        ("photo.png", "Unsupported file type"),
    ],
)
def test_read_doc_refuses_unsafe_paths(
    index: DocsIndex, docs: Path, path: str, message: str
) -> None:
    (docs.parent / "secret.md").write_text("outside", encoding="utf-8")
    (docs / ".hidden.md").write_text("hidden", encoding="utf-8")
    (docs / "photo.png").write_bytes(b"\x89PNG")

    with pytest.raises(DocsError, match=message):
        index.read_doc(path)


# ------------------------------------------------------------------- embeddings


def test_hash_embedder_is_deterministic_and_normalised() -> None:
    embedder = get_embedder("hash")
    assert isinstance(embedder, HashEmbedder)

    first, second = embedder.embed_documents(["green tea leaves", "green tea leaves"])
    assert first == second == embedder.embed_query("Green TEA leaves!")
    assert len(first) == 512
    assert abs(sum(value * value for value in first) - 1.0) < 1e-9
    assert embedder.embed_query("") == [0.0] * 512


def test_default_embedder_is_the_ollama_model() -> None:
    embedder = get_embedder(None)
    assert embedder.name == "nomic-embed-text"
