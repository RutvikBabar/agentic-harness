"""A tiny stand-in MCP server for tests, so nothing touches a real account.

Its tools come from the STUB_TOOLS environment variable (comma-separated names).
Each tool just reports that it was called.

Run over stdio:  STUB_TOOLS=get_issue,create_issue python tests/fixtures/stub_server.py
"""

from __future__ import annotations

import os
from collections.abc import Callable

from mcp.server.fastmcp import FastMCP

mcp = FastMCP(os.environ.get("STUB_NAME", "stub"), log_level="WARNING")


def _make_tool(name: str) -> Callable[[str], str]:
    def tool(text: str = "") -> str:
        return f"{name} called with {text!r}"

    return tool


for _name in filter(None, (n.strip() for n in os.environ.get("STUB_TOOLS", "").split(","))):
    mcp.add_tool(_make_tool(_name), name=_name, description=f"Stub tool {_name}. " + "x" * 300)

if __name__ == "__main__":
    mcp.run()
