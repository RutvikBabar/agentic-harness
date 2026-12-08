"""The reference-docs index: files in docs/ -> chunks -> embeddings in a local Chroma store.

Indexing is incremental: a file is re-embedded only when its content hash changes, and the
chunks of deleted files are removed. Every search result carries its source path and
location (page or line range), so the agent can cite it.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path, PurePosixPath
from typing import Any

from harness.docs.chunker import DEFAULT_MAX_TOKENS, DEFAULT_OVERLAP_TOKENS, chunk_document
from harness.docs.embeddings import DEFAULT_EMBED_BASE_URL, Embedder, get_embedder
from harness.docs.parsers import ParseError, is_supported, parse_file
from harness.settings import Settings

COLLECTION = "docs"
INDEX_VERSION = "1"  # bump when chunking or metadata changes, to force a rebuild
SEARCH_TEXT_BUDGET = 8000  # total characters of chunk text returned by one search
READ_MAX_LINES = 200
READ_MAX_CHARS = 8000


class DocsError(ValueError):
    """A docs operation was refused or could not be carried out."""


class DocsIndex:
    def __init__(
        self,
        docs_dir: Path,
        chroma_dir: Path,
        embedder: Embedder,
        *,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
    ) -> None:
        self.docs_dir = Path(docs_dir).resolve()
        self.chroma_dir = Path(chroma_dir).resolve()
        self.embedder = embedder
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens
        self._collection: Any = None

    # ----------------------------------------------------------------- storage

    def _signature(self) -> dict[str, str]:
        return {
            "embed_model": self.embedder.name,
            "index_version": INDEX_VERSION,
            "chunking": f"{self.max_tokens}/{self.overlap_tokens}",
        }

    def collection(self) -> Any:
        """The Chroma collection, rebuilt from scratch if the embedding setup changed."""
        if self._collection is not None:
            return self._collection
        import chromadb

        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(
            path=str(self.chroma_dir), settings=chromadb.Settings(anonymized_telemetry=False)
        )
        metadata = {"hnsw:space": "cosine", **self._signature()}
        # embedding_function=None: vectors are always supplied by `self.embedder`, so Chroma
        # never downloads or runs a model of its own.
        collection = client.get_or_create_collection(
            COLLECTION, metadata=metadata, embedding_function=None
        )
        stored = collection.metadata or {}
        if any(stored.get(key) != value for key, value in self._signature().items()):
            # Vectors from a different model (or chunking) cannot be mixed: start over.
            client.delete_collection(COLLECTION)
            collection = client.create_collection(
                COLLECTION, metadata=metadata, embedding_function=None
            )
        self._collection = collection
        return collection

    # ------------------------------------------------------------------- files

    def scan(self) -> dict[str, Path]:
        """Supported files under docs/, keyed by forward-slash relative path."""
        found: dict[str, Path] = {}
        if not self.docs_dir.is_dir():
            return found
        for path in sorted(self.docs_dir.rglob("*")):
            if not path.is_file() or not is_supported(path):
                continue
            relative = path.relative_to(self.docs_dir)
            if any(part.startswith(".") for part in relative.parts):
                continue
            resolved = path.resolve()
            if not resolved.is_relative_to(self.docs_dir):
                continue  # symlink pointing out of docs/
            found[relative.as_posix()] = resolved
        return found

    def resolve(self, rel: str) -> Path:
        """A caller-supplied path -> a safe file inside docs/, or DocsError."""
        if not isinstance(rel, str) or not rel.strip():
            raise DocsError("Path is empty")
        cleaned = rel.strip().replace("\\", "/")
        pure = PurePosixPath(cleaned)
        if pure.is_absolute() or Path(cleaned).is_absolute() or re.match(r"^[A-Za-z]:", cleaned):
            raise DocsError(f"Absolute paths are not allowed: {rel}")
        if ".." in pure.parts:
            raise DocsError(f"'..' is not allowed in paths: {rel}")
        target = (self.docs_dir / Path(*pure.parts)).resolve()
        if not target.is_relative_to(self.docs_dir):
            raise DocsError(f"Path escapes the docs folder: {rel}")
        if any(part.startswith(".") for part in target.relative_to(self.docs_dir).parts):
            raise DocsError(f"Hidden files are off limits: {rel}")
        if not target.is_file():
            raise DocsError(f"Document not found: {rel}")
        if not is_supported(target):
            raise DocsError(f"Unsupported file type: {rel}")
        return target

    def _indexed_hashes(self) -> dict[str, str]:
        stored = self.collection().get(include=["metadatas"])
        return {str(meta["path"]): str(meta["file_hash"]) for meta in stored["metadatas"] or []}

    # ---------------------------------------------------------------- indexing

    def sync(self) -> dict[str, Any]:
        """Bring the index in line with docs/. Returns what was done."""
        collection = self.collection()
        files = self.scan()
        indexed = self._indexed_hashes()
        stats: dict[str, Any] = {
            "indexed": [],
            "unchanged": 0,
            "removed": [],
            "errors": {},
            "chunks_added": 0,
        }

        for rel in sorted(set(indexed) - set(files)):
            collection.delete(where={"path": rel})
            stats["removed"].append(rel)

        for rel, path in files.items():
            file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            if indexed.get(rel) == file_hash:
                stats["unchanged"] += 1
                continue
            try:
                chunks = chunk_document(parse_file(path), self.max_tokens, self.overlap_tokens)
            except ParseError as exc:
                stats["errors"][rel] = str(exc)
                if rel in indexed:  # do not keep serving stale chunks of a now-broken file
                    collection.delete(where={"path": rel})
                continue
            if not chunks:
                stats["errors"][rel] = "no text to index"
                continue
            # Embed first: if the model is unreachable this raises before anything is deleted.
            vectors = self.embedder.embed_documents([chunk.text for chunk in chunks])
            if rel in indexed:
                collection.delete(where={"path": rel})
            mtime = path.stat().st_mtime
            metadatas = []
            for chunk in chunks:
                meta: dict[str, Any] = {
                    "path": rel,
                    "chunk_idx": chunk.idx,
                    "file_hash": file_hash,
                    "mtime": mtime,
                    "start_line": chunk.start_line,
                    "end_line": chunk.end_line,
                }
                if chunk.page is not None:
                    meta["page"] = chunk.page
                if chunk.heading:
                    meta["heading"] = chunk.heading
                metadatas.append(meta)
            collection.add(
                ids=[f"{rel}::{chunk.idx}" for chunk in chunks],
                embeddings=vectors,
                documents=[chunk.text for chunk in chunks],
                metadatas=metadatas,
            )
            stats["indexed"].append(rel)
            stats["chunks_added"] += len(chunks)

        stats["total_files"] = len(self._indexed_hashes())
        stats["total_chunks"] = collection.count()
        return stats

    # ----------------------------------------------------------------- queries

    @staticmethod
    def _location(meta: dict[str, Any]) -> str:
        lines = f"lines {meta['start_line']}-{meta['end_line']}"
        return f"page {meta['page']}, {lines}" if "page" in meta else lines

    def search(self, query: str, k: int = 5) -> list[dict[str, Any]]:
        """The k chunks closest to the query, each with its source path and location."""
        if not query or not query.strip():
            return []
        collection = self.collection()
        count = collection.count()
        if count == 0:
            return []
        result = collection.query(
            query_embeddings=[self.embedder.embed_query(query)],
            n_results=max(1, min(k, 10, count)),
            include=["documents", "metadatas", "distances"],
        )
        hits: list[dict[str, Any]] = []
        budget = SEARCH_TEXT_BUDGET
        for text, meta, distance in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0], strict=True
        ):
            if budget <= 0:
                break
            if len(text) > budget:
                text = text[:budget].rstrip() + " ...[truncated; use read_doc for the rest]"
            budget -= len(text)
            hit: dict[str, Any] = {
                "path": meta["path"],
                "location": self._location(meta),
                "chunk_idx": meta["chunk_idx"],
                "score": round(1.0 - float(distance), 3),
                "text": text,
            }
            if "heading" in meta:
                hit["heading"] = meta["heading"]
            hits.append(hit)
        return hits

    def list_docs(self) -> list[dict[str, Any]]:
        """Every supported file in docs/, and whether it is in the index."""
        stored = self.collection().get(include=["metadatas"])
        chunk_counts: dict[str, int] = {}
        for meta in stored["metadatas"] or []:
            chunk_counts[str(meta["path"])] = chunk_counts.get(str(meta["path"]), 0) + 1
        docs = []
        for rel, path in self.scan().items():
            docs.append(
                {
                    "path": rel,
                    "size_bytes": path.stat().st_size,
                    "indexed": rel in chunk_counts,
                    "chunks": chunk_counts.get(rel, 0),
                }
            )
        return docs

    def read_doc(self, rel: str, start: int | None = None, end: int | None = None) -> str:
        """Extracted text of one document, by 1-based line range. Capped in size."""
        path = self.resolve(rel)
        try:
            lines = parse_file(path).full_text().split("\n")
        except ParseError as exc:
            raise DocsError(f"Cannot read {rel}: {exc}") from exc
        total = len(lines)
        first = max(1, start or 1)
        if first > total:
            raise DocsError(f"{rel} has only {total} lines")
        last = min(total, end if end is not None else first + READ_MAX_LINES - 1)
        if last < first:
            raise DocsError("`end` must not be before `start`")
        last = min(last, first + READ_MAX_LINES - 1)
        selected = lines[first - 1 : last]
        text = "\n".join(selected)
        if len(text) > READ_MAX_CHARS:
            text = text[:READ_MAX_CHARS]
            last = first + text.count("\n")
        header = f"{rel} (lines {first}-{last} of {total})"
        more = f"\n[more: call read_doc with start={last + 1}]" if last < total else ""
        return f"{header}\n{text}{more}"


def docs_index_from_settings(settings: Settings) -> DocsIndex:
    """Build the index the same way the docs MCP server does, from config/servers.yaml."""
    from harness.registry import expand_server_env  # local import: registry is a leaf otherwise

    env = expand_server_env("docs", settings)
    docs_dir = Path(env.get("DOCS_PATH") or settings.docs_dir)
    chroma = Path(env.get("CHROMA_PATH") or settings.data_dir / "chroma")
    if not chroma.is_absolute():
        chroma = settings.root / chroma
    embedder = get_embedder(env.get("EMBED_MODEL"), env.get("EMBED_BASE_URL"))
    return DocsIndex(docs_dir, chroma, embedder)


__all__ = ["DEFAULT_EMBED_BASE_URL", "DocsError", "DocsIndex", "docs_index_from_settings"]
