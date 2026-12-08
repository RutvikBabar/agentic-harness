"""MCP server registry: reads config/servers.yaml and opens the enabled servers.

Phase 2 scope: load enabled servers and hand their tools to the graph.
Phase 3 adds policy filtering (allow / ask / hidden), the tool cap and `harness tools`.
"""

from __future__ import annotations

import os
import re
import sys
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from pydantic import BaseModel, Field

from harness.settings import ConfigError, Settings, load_yaml

_VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class ServerConfig(BaseModel):
    """One entry under `servers:` in config/servers.yaml."""

    enabled: bool = True
    transport: str = "stdio"
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    url: str | None = None


def load_servers(settings: Settings) -> dict[str, ServerConfig]:
    """All servers from the registry file, enabled or not."""
    path = settings.config_dir / "servers.yaml"
    raw = load_yaml(path).get("servers") or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"`servers` in {path} must be a mapping")
    servers: dict[str, ServerConfig] = {}
    for name, entry in raw.items():
        try:
            servers[str(name)] = ServerConfig.model_validate(entry or {})
        except ValueError as exc:
            raise ConfigError(f"Invalid server '{name}' in {path}: {exc}") from exc
    return servers


def _expand(value: str, server: str, settings: Settings) -> str:
    """Replace ${NAME} from the environment, falling back to settings for known paths."""
    defaults = {"VAULT_PATH": str(settings.vault_dir), "DOCS_PATH": str(settings.docs_dir)}

    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        found = os.environ.get(name) or defaults.get(name)
        if not found:
            raise ConfigError(
                f"Server '{server}' needs ${{{name}}}, but it is not set. Add it to .env."
            )
        return found

    return _VARIABLE.sub(replace, value)


def build_connections(settings: Settings) -> dict[str, dict[str, Any]]:
    """Connection settings for every ENABLED server, in MultiServerMCPClient's format."""
    connections: dict[str, dict[str, Any]] = {}
    for name, server in load_servers(settings).items():
        if not server.enabled:
            continue
        if server.transport == "stdio":
            if not server.command:
                raise ConfigError(f"Server '{name}' uses stdio but has no `command`")
            # "python" means "the interpreter running Harness", so the server sees the same
            # installed packages no matter how Harness was started.
            command = sys.executable if server.command in ("python", "python3") else server.command
            connections[name] = {
                "transport": "stdio",
                "command": command,
                "args": [_expand(arg, name, settings) for arg in server.args],
                "env": {k: _expand(v, name, settings) for k, v in server.env.items()},
                "cwd": str(settings.root),
            }
        else:
            if not server.url:
                raise ConfigError(f"Server '{name}' uses {server.transport} but has no `url`")
            connections[name] = {
                "transport": server.transport,
                "url": _expand(server.url, name, settings),
            }
    return connections


@asynccontextmanager
async def open_tools(settings: Settings) -> AsyncIterator[list[BaseTool]]:
    """Start every enabled server and yield their tools.

    Each server keeps one session open for the whole `async with` block, so a stdio
    server is started once rather than once per tool call.
    """
    connections = build_connections(settings)
    if not connections:
        yield []
        return
    client = MultiServerMCPClient(connections)  # type: ignore[arg-type]
    async with AsyncExitStack() as stack:
        tools: list[BaseTool] = []
        for name in connections:
            session = await stack.enter_async_context(client.session(name))
            tools.extend(await load_mcp_tools(session))
        yield tools


async def list_server_tools(settings: Settings) -> dict[str, list[str] | Exception]:
    """Start each enabled server on its own and report its tool names, or the error."""
    report: dict[str, list[str] | Exception] = {}
    connections = build_connections(settings)
    for name, connection in connections.items():
        try:
            client = MultiServerMCPClient({name: connection})  # type: ignore[dict-item]
            async with client.session(name) as session:
                report[name] = sorted(tool.name for tool in await load_mcp_tools(session))
        except Exception as exc:  # noqa: BLE001 - reported to the user by `harness doctor`
            report[name] = exc
    return report
