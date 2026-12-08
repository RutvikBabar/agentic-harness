"""MCP server registry: the only place that knows which servers exist.

Reads config/servers.yaml, starts the enabled servers, discovers their tools, and applies
config/policy.yaml to each one. The core (graph, nodes) never names a server: adding or
removing a capability is a YAML edit.
"""

from __future__ import annotations

import os
import re
import sys
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from typing import Any

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from pydantic import BaseModel, Field

from harness.policy import Mode, PolicyConfig, load_policy, resolve_mode
from harness.settings import ConfigError, Settings, load_yaml

_VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
MAX_DESCRIPTION_CHARS = 200  # small local models cope better with short tool descriptions


@dataclass
class ToolInfo:
    """One discovered tool and what policy decided about it."""

    server: str
    name: str  # unprefixed, as the server reports it; policy patterns match this
    exposed_name: str  # `<server>_<name>`: what the model sees, unique across servers
    mode: Mode
    reason: str
    description: str
    tool: BaseTool  # already renamed to `exposed_name`

    @property
    def exposed(self) -> bool:
        """Whether the agent gets this tool.

        `allow` and `ask` tools are both handed to the agent. An `ask` tool cannot run
        until the user approves that call: the gate node pauses the graph first.
        """
        return self.mode in ("allow", "ask")


def _exposed_name(server: str, tool: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", f"{server}_{tool}")


def _short_description(text: str | None) -> str:
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= MAX_DESCRIPTION_CHARS:
        return cleaned
    return cleaned[: MAX_DESCRIPTION_CHARS - 3].rstrip() + "..."


def classify(server_tools: dict[str, list[BaseTool]], policy: PolicyConfig) -> list[ToolInfo]:
    """Apply policy to discovered tools, then the cap on how many the agent may see."""
    infos: list[ToolInfo] = []
    for server, tools in server_tools.items():
        for tool in tools:
            mode, reason = resolve_mode(policy, server, tool.name)
            exposed_name = _exposed_name(server, tool.name)
            description = _short_description(tool.description)
            renamed = tool.model_copy(update={"name": exposed_name, "description": description})
            infos.append(
                ToolInfo(server, tool.name, exposed_name, mode, reason, description, renamed)
            )
    exposed = [info for info in infos if info.exposed]
    for info in exposed[policy.max_tools_exposed :]:
        info.mode = "hidden"
        info.reason = f"over max_tools_exposed ({policy.max_tools_exposed})"
    return infos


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


def expand_server_env(server: str, settings: Settings) -> dict[str, str]:
    """The environment a server is started with, as configured in servers.yaml.

    Lets the CLI (`harness reindex`, `harness doctor`) use exactly the settings the server
    itself will see. Returns {} when the server is not in the registry.
    """
    config = load_servers(settings).get(server)
    if config is None:
        return {}
    return {key: _expand(value, server, settings) for key, value in config.env.items()}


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
async def discover(settings: Settings) -> AsyncIterator[list[ToolInfo]]:
    """Start every enabled server and yield every tool it offers, with its policy mode.

    Each server keeps one session open for the whole `async with` block, so a stdio
    server is started once rather than once per tool call.
    """
    policy = load_policy(settings)
    connections = build_connections(settings)
    if not connections:
        yield []
        return
    client = MultiServerMCPClient(connections)  # type: ignore[arg-type]
    async with AsyncExitStack() as stack:
        server_tools: dict[str, list[BaseTool]] = {}
        for name in connections:
            session = await stack.enter_async_context(client.session(name))
            server_tools[name] = await load_mcp_tools(session)
        yield classify(server_tools, policy)


@asynccontextmanager
async def open_tools(settings: Settings) -> AsyncIterator[list[BaseTool]]:
    """Like `discover`, but yields only the `allow` tools, as plain tools.

    `ask` tools are deliberately left out: a plain tool carries no policy, so nothing
    would stop it from running unapproved. To use them, pass the `discover` result to
    `build_graph(infos=...)`, which puts the approval gate in front of them.
    """
    async with discover(settings) as infos:
        yield [info.tool for info in infos if info.mode == "allow"]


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
