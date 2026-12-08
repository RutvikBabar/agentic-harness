"""Reference-docs MCP server: search and read the files dropped into docs/.

Run over stdio:  python mcp_servers/docs_server.py
Environment: DOCS_PATH (default ./docs), CHROMA_PATH (default ./data/chroma),
EMBED_MODEL (default nomic-embed-text), EMBED_BASE_URL (default http://localhost:11434).

On startup the index is brought up to date in the background, so a file dropped into
docs/ is searchable on the next start. The first tool call waits for that to finish.
Libraries are loaded before the server starts listening (see `_warm_up` for why).
"""

from __future__ import annotations

import json
import os
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

from harness.docs.embeddings import get_embedder
from harness.docs.index import DocsIndex

# WARNING level: per-request INFO lines on stderr would clutter the chat terminal.
mcp = FastMCP("docs", log_level="WARNING")

_lock = threading.Lock()  # one index operation at a time
_startup: dict[str, Any] = {"thread": None, "error": None}


@lru_cache(maxsize=1)
def get_index() -> DocsIndex:
    return DocsIndex(
        Path(os.environ.get("DOCS_PATH") or "docs"),
        Path(os.environ.get("CHROMA_PATH") or "data/chroma"),
        get_embedder(os.environ.get("EMBED_MODEL"), os.environ.get("EMBED_BASE_URL")),
    )


def _startup_sync() -> None:
    try:
        with _lock:
            get_index().sync()
    except Exception as exc:  # noqa: BLE001 - surfaced to the caller of the next tool
        _startup["error"] = str(exc)


def _ready() -> DocsIndex:
    """Wait for the startup sync, then hand out the index."""
    thread = _startup["thread"]
    if thread is not None:
        thread.join()
    return get_index()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


@mcp.tool()
def search_docs(query: str, k: int = 5) -> str:
    """Search the user's documents (manuals, PDFs, notes, files) for facts. Use for any
    factual question. Returns passages with source `path` and `location`; cite both."""
    index = _ready()
    with _lock:
        hits = index.search(query, k)
    if not hits and _startup["error"]:
        return _json({"error": f"The index could not be built: {_startup['error']}"})
    return _json(hits)


@mcp.tool()
def list_docs() -> str:
    """List the reference documents and whether each one is indexed."""
    index = _ready()
    with _lock:
        return _json(index.list_docs())


@mcp.tool()
def read_doc(path: str, start: int | None = None, end: int | None = None) -> str:
    """Read a reference document's text by line range (1-based). `path` as returned by
    search_docs or list_docs. Use it to see more around a search result."""
    return _ready().read_doc(path, start, end)


@mcp.tool()
def reindex() -> str:
    """Re-scan the docs folder: index new or changed files and drop deleted ones."""
    index = _ready()
    with _lock:
        stats = index.sync()
    _startup["error"] = None
    return _json(stats)


def _warm_up() -> None:
    """Load every native library and open the index BEFORE the server starts reading stdin.

    On Windows, loading a DLL (numpy via chromadb, lxml via python-docx) from another thread
    blocks for as long as the main thread has a read pending on the stdin pipe, which for a
    stdio MCP server is always. So nothing may be imported lazily after `mcp.run()`.
    """
    try:
        import docx  # noqa: F401
        import pypdf  # noqa: F401

        get_index().collection().count()
    except Exception as exc:  # noqa: BLE001 - reported by the first tool call instead
        _startup["error"] = str(exc)


if __name__ == "__main__":
    _warm_up()
    if _startup["error"] is None:
        _startup["thread"] = threading.Thread(target=_startup_sync, daemon=True)
        _startup["thread"].start()
    mcp.run()
