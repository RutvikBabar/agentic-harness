"""Registry + policy against stand-in GitHub and Outlook servers started over stdio."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import HumanMessage, ToolMessage
from typer.testing import CliRunner

from harness import cli
from harness.graph import build_graph
from harness.registry import MAX_DESCRIPTION_CHARS, discover, open_tools
from harness.settings import Settings, get_settings
from tests.fixtures.fake_model import make_fake_model, tool_call

REPO_ROOT = Path(__file__).resolve().parents[2]
runner = CliRunner()

GITHUB_TOOLS = "get_issue,list_issues,search_code,create_issue,merge_pull_request,fork_repository"
OUTLOOK_TOOLS = "list_messages,send_mail,list_drafts"

POLICY_YAML = """\
default_mode: read_only
servers:
  outlook:
    allow: ["*list*","*read*","*search*","*get*"]
    ask:   ["*send*","*reply*","*draft*","*create_event*","*delete*","*move*"]
  github:
    allow: ["*get*","*list*","*search*"]
    ask:   ["*create*","*update*","*comment*","*merge*","*push*"]
max_tools_exposed: 25
"""


def _servers_yaml(github: bool = True, outlook: bool = True) -> str:
    def entry(name: str, enabled: bool, tools: str) -> str:
        return (
            f"  {name}:\n"
            f"    enabled: {str(enabled).lower()}\n"
            "    transport: stdio\n"
            "    command: python\n"
            '    args: ["stub_server.py"]\n'
            f'    env: {{STUB_NAME: "{name}", STUB_TOOLS: "{tools}"}}\n'
        )

    return (
        "servers:\n"
        + entry("github", github, GITHUB_TOOLS)
        + entry("outlook", outlook, OUTLOOK_TOOLS)
    )


@pytest.fixture
def stub_project(project: Path) -> Settings:
    """The throwaway project with two stand-in servers and the policy from PLAN.md."""
    shutil.copy(REPO_ROOT / "tests" / "fixtures" / "stub_server.py", project)
    (project / "config" / "servers.yaml").write_text(_servers_yaml(), encoding="utf-8")
    (project / "config" / "policy.yaml").write_text(POLICY_YAML, encoding="utf-8")
    return get_settings()


def _set_servers(settings: Settings, **enabled: bool) -> None:
    """Edit the YAML only. This is the 'no code change' part of the acceptance test."""
    (settings.config_dir / "servers.yaml").write_text(_servers_yaml(**enabled), encoding="utf-8")


def _set_policy(settings: Settings, text: str) -> None:
    (settings.config_dir / "policy.yaml").write_text(text, encoding="utf-8")


def _text(result: Any) -> str:
    if isinstance(result, list):
        return "".join(b if isinstance(b, str) else str(b.get("text", "")) for b in result)
    return str(result)


async def _modes(settings: Settings) -> dict[str, str]:
    async with discover(settings) as infos:
        return {f"{info.server}.{info.name}": info.mode for info in infos}


async def _exposed(settings: Settings) -> list[str]:
    async with open_tools(settings) as tools:
        return [tool.name for tool in tools]


# ------------------------------------------------------------- discovery + policy


async def test_every_tool_is_discovered_and_classified(stub_project: Settings) -> None:
    assert await _modes(stub_project) == {
        "github.get_issue": "allow",
        "github.list_issues": "allow",
        "github.search_code": "allow",
        "github.create_issue": "ask",
        "github.merge_pull_request": "ask",
        "github.fork_repository": "hidden",
        "outlook.list_messages": "allow",
        "outlook.send_mail": "ask",
        "outlook.list_drafts": "ask",
    }


async def test_only_allowed_tools_reach_the_agent_with_prefixed_names(
    stub_project: Settings,
) -> None:
    assert await _exposed(stub_project) == [
        "github_get_issue",
        "github_list_issues",
        "github_search_code",
        "outlook_list_messages",
    ]


async def test_write_tools_are_never_handed_out_as_plain_tools(stub_project: Settings) -> None:
    model = make_fake_model()
    async with open_tools(stub_project) as tools:
        build_graph(model, "system", None, tools)

    assert not any(
        word in name for name in model.bound_tools for word in ("create", "merge", "send", "draft")
    )
    assert len(model.bound_tools) == 4


async def test_renamed_tool_still_calls_the_right_server_tool(stub_project: Settings) -> None:
    async with open_tools(stub_project) as tools:
        by_name = {tool.name: tool for tool in tools}
        result = await by_name["github_get_issue"].ainvoke({"text": "#42"})
        other = await by_name["outlook_list_messages"].ainvoke({"text": "inbox"})

    assert _text(result) == "get_issue called with '#42'"
    assert _text(other) == "list_messages called with 'inbox'"


async def test_descriptions_are_trimmed_for_small_models(stub_project: Settings) -> None:
    async with discover(stub_project) as infos:
        for info in infos:
            assert len(info.description) <= MAX_DESCRIPTION_CHARS
            assert info.description.endswith("...")
            assert info.tool.description == info.description


async def test_agent_can_call_an_allowed_tool_through_the_graph(stub_project: Settings) -> None:
    model = make_fake_model([tool_call("github_list_issues", text="open"), "Two open issues."])
    async with open_tools(stub_project) as tools:
        graph = build_graph(model, "system", None, tools)
        result = await graph.ainvoke({"messages": [HumanMessage(content="open issues?")]})

    tool_message = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert _text(tool_message.content) == "list_issues called with 'open'"


async def test_without_policy_attached_a_write_tool_cannot_be_called(
    stub_project: Settings,
) -> None:
    """A model that hallucinates a write tool gets an error, not a side effect."""
    model = make_fake_model([tool_call("github_create_issue", text="x"), "I cannot do that."])
    async with open_tools(stub_project) as tools:
        graph = build_graph(model, "system", None, tools)
        result = await graph.ainvoke({"messages": [HumanMessage(content="open an issue")]})

    tool_message = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert tool_message.status == "error"
    assert "create_issue called" not in _text(tool_message.content)


# ---------------------------------------------------------- Phase 3 acceptance


async def test_disabling_a_server_in_yaml_removes_its_tools(stub_project: Settings) -> None:
    """Phase 3 acceptance: a YAML edit alone adds or removes a server's tools."""
    before = await _exposed(stub_project)
    assert any(name.startswith("github_") for name in before)

    _set_servers(stub_project, github=False)
    after = await _exposed(stub_project)
    assert after == ["outlook_list_messages"]
    assert not any(key.startswith("github.") for key in await _modes(stub_project))

    _set_servers(stub_project, github=True)
    assert await _exposed(stub_project) == before


async def test_disabling_every_server_leaves_no_tools(stub_project: Settings) -> None:
    _set_servers(stub_project, github=False, outlook=False)

    assert await _exposed(stub_project) == []
    assert await _modes(stub_project) == {}


async def test_policy_edit_alone_changes_what_is_exposed(stub_project: Settings) -> None:
    _set_policy(
        stub_project, POLICY_YAML.replace('allow: ["*get*","*list*","*search*"]', "allow: []")
    )

    assert await _exposed(stub_project) == ["outlook_list_messages"]


async def test_tool_cap_hides_the_overflow(stub_project: Settings) -> None:
    _set_policy(stub_project, POLICY_YAML.replace("max_tools_exposed: 25", "max_tools_exposed: 2"))

    assert await _exposed(stub_project) == ["github_get_issue", "github_list_issues"]
    async with discover(stub_project) as infos:
        over = [i for i in infos if "max_tools_exposed" in i.reason]
    # The cap counts every tool the agent would be given, approval-required ones included.
    assert [i.name for i in over] == [
        "search_code",
        "create_issue",
        "merge_pull_request",
        "list_messages",
        "send_mail",
        "list_drafts",
    ]
    assert all(i.mode == "hidden" for i in over)


async def test_default_mode_allow_exposes_unmatched_tools_but_not_ask_tools(
    stub_project: Settings,
) -> None:
    _set_policy(stub_project, POLICY_YAML.replace("default_mode: read_only", "default_mode: allow"))
    exposed = await _exposed(stub_project)

    assert "github_fork_repository" in exposed
    assert "github_create_issue" not in exposed  # still `ask`: never handed out as a plain tool


# ------------------------------------------------------------------------ CLI


def test_tools_command_prints_every_tool_and_its_mode(stub_project: Settings) -> None:
    result = runner.invoke(cli.app, ["tools"], terminal_width=200)

    assert result.exit_code == 0, result.output
    for name in ("get_issue", "create_issue", "fork_repository", "send_mail", "list_drafts"):
        assert name in result.output
    assert "4 allowed, 4 need approval, 1 hidden" in result.output


def test_tools_command_reflects_a_disabled_server(stub_project: Settings) -> None:
    _set_servers(stub_project, github=False)
    result = runner.invoke(cli.app, ["tools"], terminal_width=200)

    assert "get_issue" not in result.output
    assert "1 allowed, 2 need approval, 0 hidden" in result.output


def test_tools_command_with_no_servers(stub_project: Settings) -> None:
    _set_servers(stub_project, github=False, outlook=False)
    result = runner.invoke(cli.app, ["tools"])

    assert result.exit_code == 0
    assert "No MCP servers are enabled" in result.output


def test_tools_save_writes_the_docs_file(stub_project: Settings) -> None:
    result = runner.invoke(cli.app, ["tools", "--save"], terminal_width=200)

    assert result.exit_code == 0, result.output
    text = (stub_project.docs_dir / "TOOLS.md").read_text(encoding="utf-8")
    assert "## github" in text and "## outlook" in text
    assert "| `get_issue` | allow | `github_get_issue` |" in text
    assert "| `create_issue` | ask | `github_create_issue` |" in text
    assert "| `fork_repository` | hidden | - |" in text


def test_chat_shows_the_tool_table_and_slash_tools(
    stub_project: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = make_fake_model()
    monkeypatch.setattr(cli, "get_model", lambda *args, **kwargs: model)
    result = runner.invoke(cli.app, ["chat"], input="/tools\n/quit\n", terminal_width=200)

    assert result.exit_code == 0, result.output
    assert result.output.count("MCP tools and policy") == 2  # at startup and for /tools
    assert "tools: 8" in result.output
    # The model is given allow and ask tools; the gate stops the ask ones (see test_gate.py).
    assert sorted(model.bound_tools) == [
        "github_create_issue",
        "github_get_issue",
        "github_list_issues",
        "github_merge_pull_request",
        "github_search_code",
        "outlook_list_drafts",
        "outlook_list_messages",
        "outlook_send_mail",
    ]
