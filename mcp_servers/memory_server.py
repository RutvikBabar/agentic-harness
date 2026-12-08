"""Memory MCP server: long-term memory backed by an Obsidian vault.

Run over stdio:  python mcp_servers/memory_server.py
The vault location comes from the VAULT_PATH environment variable (default: ./vault).

All safety rules live in `harness.memory.vault.Vault`; this file only exposes its methods
as MCP tools. Tool descriptions are kept short on purpose: small local models read them.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

from harness.memory.vault import Vault

# WARNING level: per-request INFO lines on stderr would clutter the chat terminal.
mcp = FastMCP("memory", log_level="WARNING")


@lru_cache(maxsize=1)
def get_vault() -> Vault:
    vault = Vault(Path(os.environ.get("VAULT_PATH") or "vault"))
    vault.ensure_layout()
    return vault


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


@mcp.tool()
def search_notes(query: str, type: str | None = None, limit: int = 5) -> str:
    """Search long-term memory by keywords. Optional type: fact, preference, decision,
    project, person. Returns matching notes with path and snippet."""
    return _json(get_vault().search_notes(query, type, limit))


@mcp.tool()
def read_note(path: str) -> str:
    """Read the full text of one memory note. `path` is vault-relative, as returned by
    search_notes or list_recent."""
    return get_vault().read_note(path)


@mcp.tool()
def write_memory(
    title: str,
    content: str,
    type: str = "fact",
    tags: list[str] | None = None,
    source: str = "thread:main",
    sensitive: bool = False,
) -> str:
    """Save a durable fact, preference or decision to long-term memory. Short title; content in
    third person ("User prefers X."). type: fact, preference, decision, project, person."""
    return _json(get_vault().write_memory(title, content, type, tags, source, sensitive))


@mcp.tool()
def update_note(path: str, content: str) -> str:
    """Replace the body of an existing memory note. `path` is vault-relative."""
    return _json(get_vault().update_note(path, content))


@mcp.tool()
def append_daily(content: str) -> str:
    """Append one timestamped line to today's daily log note."""
    return _json(get_vault().append_daily(content))


@mcp.tool()
def list_recent(n: int = 10) -> str:
    """List the most recently updated memory notes."""
    return _json(get_vault().list_recent(n))


@mcp.tool()
def archive_note(path: str) -> str:
    """Forget a memory note by moving it to the archive. Nothing is deleted."""
    return _json(get_vault().archive_note(path))


if __name__ == "__main__":
    mcp.run()
