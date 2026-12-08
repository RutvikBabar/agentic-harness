"""The set of tools one graph works with, and what policy says about each.

Nodes ask the toolbox, never the registry: "which tool has this name?", "does it need
approval?", "is there a tool `search_notes` on server `memory`?".
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from langchain_core.tools import BaseTool

from harness.registry import ToolInfo


def content_text(content: Any) -> str:
    """Tool output as plain text, whichever shape the MCP adapter returned."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block if isinstance(block, str) else str(block.get("text", ""))
            for block in content
            if isinstance(block, str) or isinstance(block, dict)
        )
    return str(content)


class Toolbox:
    def __init__(self, infos: Sequence[ToolInfo]) -> None:
        self.infos = list(infos)
        self._by_exposed = {info.exposed_name: info for info in self.infos if info.exposed}
        self._by_origin = {(info.server, info.name): info for info in self.infos if info.exposed}

    @classmethod
    def from_tools(cls, tools: Sequence[BaseTool]) -> Toolbox:
        """Plain tools with no policy attached: all of them are treated as `allow`."""
        return cls(
            [
                ToolInfo("", tool.name, tool.name, "allow", "no policy", tool.description, tool)
                for tool in tools
            ]
        )

    @property
    def tools(self) -> list[BaseTool]:
        """What the model is bound to: `allow` and `ask` tools."""
        return [info.tool for info in self._by_exposed.values()]

    def info(self, exposed_name: str) -> ToolInfo | None:
        return self._by_exposed.get(exposed_name)

    def find(self, server: str, name: str) -> ToolInfo | None:
        """A tool by where it comes from, e.g. ("memory", "search_notes")."""
        return self._by_origin.get((server, name))

    async def call_json(self, server: str, name: str, args: dict[str, Any]) -> Any:
        """Call a tool directly (not through the model) and parse its JSON reply.

        Returns None when the tool is not available. Raises on tool or JSON errors.
        """
        info = self.find(server, name)
        if info is None:
            return None
        return json.loads(content_text(await info.tool.ainvoke(args)))
