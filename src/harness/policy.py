"""Tool policy: decides, per tool, whether the agent may use it.

Modes:
- allow  : the agent can call the tool freely.
- ask    : the tool has side effects; it needs the user's approval for every call.
- hidden : the agent never sees the tool.

Patterns in config/policy.yaml are globs matched against the UNPREFIXED tool name
(`create_issue`, not `github_create_issue`), case-insensitively.

Precedence, safest first: a tool that matches an `ask` pattern is `ask` even if it also
matches `allow` (so `list_drafts` under `allow: *list*` / `ask: *draft*` needs approval).
A tool that matches nothing gets the default mode; with `read_only` that means hidden.
"""

from __future__ import annotations

from fnmatch import fnmatchcase
from typing import Literal

from pydantic import BaseModel, Field

from harness.settings import ConfigError, Settings, load_yaml

Mode = Literal["allow", "ask", "hidden"]
DefaultMode = Literal["read_only", "ask", "allow"]

_DEFAULT_TO_MODE: dict[str, Mode] = {"read_only": "hidden", "ask": "ask", "allow": "allow"}


class ServerPolicy(BaseModel):
    allow: list[str] = Field(default_factory=list)
    ask: list[str] = Field(default_factory=list)


class PolicyConfig(BaseModel):
    default_mode: DefaultMode = "read_only"
    servers: dict[str, ServerPolicy] = Field(default_factory=dict)
    max_tools_exposed: int = Field(default=25, ge=1)


def load_policy(settings: Settings) -> PolicyConfig:
    path = settings.config_dir / "policy.yaml"
    try:
        return PolicyConfig.model_validate(load_yaml(path))
    except ValueError as exc:
        raise ConfigError(f"Invalid policy in {path}: {exc}") from exc


def _matches(tool: str, patterns: list[str]) -> str | None:
    """The first pattern that matches the tool name, if any."""
    name = tool.lower()
    for pattern in patterns:
        if fnmatchcase(name, pattern.lower()):
            return pattern
    return None


def resolve_mode(policy: PolicyConfig, server: str, tool: str) -> tuple[Mode, str]:
    """Return (mode, reason) for one tool. `tool` is the unprefixed name."""
    rules = policy.servers.get(server)
    if rules is not None:
        pattern = _matches(tool, rules.ask)
        if pattern is not None:
            return "ask", f"matches ask pattern {pattern}"
        pattern = _matches(tool, rules.allow)
        if pattern is not None:
            return "allow", f"matches allow pattern {pattern}"
        why = "no pattern matches"
    else:
        why = "server has no policy entry"
    return _DEFAULT_TO_MODE[policy.default_mode], f"{why}; default_mode is {policy.default_mode}"
