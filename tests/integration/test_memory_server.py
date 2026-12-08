"""The real memory MCP server, started over stdio, as the agent uses it."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver

from harness.graph import build_graph
from harness.registry import build_connections, list_server_tools, load_servers, open_tools
from harness.settings import ConfigError, Settings, get_settings
from tests.fixtures.fake_model import make_fake_model, tool_call

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_TOOLS = [
    "append_daily",
    "archive_note",
    "list_recent",
    "read_note",
    "search_notes",
    "update_note",
    "write_memory",
]
EXPECTED_TOOLS = [f"memory_{name}" for name in RAW_TOOLS]  # as exposed to the agent
SERVERS_YAML = """\
servers:
  memory:
    enabled: true
    transport: stdio
    command: python
    args: ["mcp_servers/memory_server.py"]
    env: {VAULT_PATH: "${VAULT_PATH}"}
  github:
    enabled: false
    transport: stdio
    command: docker
    args: ["run", "ghcr.io/github/github-mcp-server"]
    env: {GITHUB_PERSONAL_ACCESS_TOKEN: "${GITHUB_TOKEN}"}
"""


@pytest.fixture
def memory_project(project: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    """The throwaway project, with the real memory server enabled and an empty vault."""
    (project / "config" / "servers.yaml").write_text(SERVERS_YAML, encoding="utf-8")
    (project / "mcp_servers").mkdir()
    shutil.copy(REPO_ROOT / "mcp_servers" / "memory_server.py", project / "mcp_servers")
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    for key in ("GIT_AUTHOR_NAME", "GIT_COMMITTER_NAME"):
        monkeypatch.setenv(key, "Test")
    for key in ("GIT_AUTHOR_EMAIL", "GIT_COMMITTER_EMAIL"):
        monkeypatch.setenv(key, "test@example.com")
    return get_settings()


def _by_name(tools: list[BaseTool]) -> dict[str, BaseTool]:
    """Tools keyed by their short name (without the `memory_` prefix)."""
    return {tool.name.removeprefix("memory_"): tool for tool in tools}


def _text(result: Any) -> str:
    """Tool output as plain text, whichever shape the adapter returns."""
    if isinstance(result, str):
        return result
    if isinstance(result, list):
        return "".join(
            block if isinstance(block, str) else str(block.get("text", "")) for block in result
        )
    return str(result)


# ------------------------------------------------------------------- registry


def test_only_enabled_servers_get_a_connection(memory_project: Settings) -> None:
    assert set(load_servers(memory_project)) == {"memory", "github"}
    connections = build_connections(memory_project)

    assert set(connections) == {"memory"}
    assert connections["memory"]["env"] == {"VAULT_PATH": str(memory_project.vault_dir)}
    assert connections["memory"]["cwd"] == str(memory_project.root)


def test_vault_path_from_the_environment_wins(
    memory_project: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VAULT_PATH", str(tmp_path / "elsewhere"))
    connections = build_connections(get_settings())
    assert connections["memory"]["env"]["VAULT_PATH"] == str(tmp_path / "elsewhere")


def test_enabled_server_with_a_missing_variable_is_a_clear_error(memory_project: Settings) -> None:
    path = memory_project.config_dir / "servers.yaml"
    path.write_text(SERVERS_YAML.replace("enabled: false", "enabled: true"), encoding="utf-8")

    with pytest.raises(ConfigError, match="GITHUB_TOKEN"):
        build_connections(memory_project)


async def test_no_enabled_servers_means_no_tools(settings: Settings) -> None:
    async with open_tools(settings) as tools:
        assert tools == []


# ------------------------------------------------------------- server over stdio


async def test_server_exposes_exactly_the_planned_tools(memory_project: Settings) -> None:
    async with open_tools(memory_project) as tools:
        assert sorted(tool.name for tool in tools) == EXPECTED_TOOLS
        assert all(tool.description and len(tool.description) <= 200 for tool in tools)

    assert await list_server_tools(memory_project) == {"memory": RAW_TOOLS}


async def test_write_search_read_archive_over_stdio(memory_project: Settings) -> None:
    async with open_tools(memory_project) as tools:
        t = _by_name(tools)

        written = json.loads(
            _text(
                await t["write_memory"].ainvoke(
                    {
                        "title": "Favourite tea",
                        "content": "User's favourite tea is Darjeeling.",
                        "type": "preference",
                        "tags": ["tea"],
                    }
                )
            )
        )
        assert written == {
            "action": "created",
            "path": "Memory/Preferences/favourite-tea.md",
            "id": written["id"],
        }

        hits = json.loads(_text(await t["search_notes"].ainvoke({"query": "favourite tea"})))
        assert [hit["path"] for hit in hits] == ["Memory/Preferences/favourite-tea.md"]
        assert "Darjeeling" in hits[0]["snippet"]

        note = _text(await t["read_note"].ainvoke({"path": written["path"]}))
        assert note.startswith("---\n") and "Darjeeling" in note

        await t["append_daily"].ainvoke({"content": "Saved tea preference."})
        recent = json.loads(_text(await t["list_recent"].ainvoke({"n": 5})))
        assert [n["title"] for n in recent] == ["Favourite tea"]

        archived = json.loads(_text(await t["archive_note"].ainvoke({"path": written["path"]})))
        assert archived["to"] == "_archive/Memory/Preferences/favourite-tea.md"
        assert json.loads(_text(await t["search_notes"].ainvoke({"query": "tea"}))) == []

    vault = memory_project.vault_dir
    assert (vault / "_archive" / "Memory" / "Preferences" / "favourite-tea.md").is_file()
    assert (vault / ".git").exists()  # the server committed its writes


async def test_server_refuses_path_escapes(memory_project: Settings, tmp_path: Path) -> None:
    victim = memory_project.root / "victim.md"
    victim.write_text("keep me", encoding="utf-8")

    async with open_tools(memory_project) as tools:
        t = _by_name(tools)
        for name, args in (
            ("read_note", {"path": "../victim.md"}),
            ("update_note", {"path": "../victim.md", "content": "overwritten"}),
            ("archive_note", {"path": "../victim.md"}),
        ):
            # The adapter hands a tool failure back as text for the model to read.
            outcome = _text(await t[name].ainvoke(args))
            assert f"Error executing tool {name}" in outcome
            assert "'..' is not allowed in paths" in outcome

    assert victim.read_text(encoding="utf-8") == "keep me"


# ---------------------------------------------------- Phase 2 acceptance (fake model)


async def test_fact_stored_in_one_thread_is_retrieved_in_another(memory_project: Settings) -> None:
    """Phase 2 acceptance: the agent stores a fact in thread A and retrieves it in thread B."""
    model = make_fake_model(
        [
            tool_call(
                "memory_write_memory",
                title="Favourite number",
                content="User's favourite number is 47.",
                type="fact",
            ),
            "Saved.",
            tool_call("memory_search_notes", query="favourite number"),
            "Your favourite number is 47.",
        ]
    )

    async with open_tools(memory_project) as tools:
        graph = build_graph(model, "You are a test assistant.", InMemorySaver(), tools)
        assert sorted(model.bound_tools) == EXPECTED_TOOLS

        await graph.ainvoke(
            {"messages": [HumanMessage(content="Remember: my favourite number is 47.")]},
            {"configurable": {"thread_id": "thread-a"}},
        )
        result = await graph.ainvoke(
            {"messages": [HumanMessage(content="What is my favourite number?")]},
            {"configurable": {"thread_id": "thread-b"}},
        )

    # Thread B never saw thread A's conversation...
    first_prompt_in_b = [str(m.content) for m in model.calls[2]]
    assert first_prompt_in_b == ["You are a test assistant.", "What is my favourite number?"]
    # ...yet the fact came back, through the vault.
    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 1
    assert "User's favourite number is 47." in _text(tool_messages[0].content)
    assert result["messages"][-1].content == "Your favourite number is 47."


async def test_a_failing_tool_call_is_reported_to_the_model_not_raised(
    memory_project: Settings,
) -> None:
    model = make_fake_model(
        [tool_call("memory_read_note", path="../../etc/passwd.md"), "I could not read that."]
    )

    async with open_tools(memory_project) as tools:
        graph = build_graph(model, "You are a test assistant.", None, tools)
        result = await graph.ainvoke({"messages": [HumanMessage(content="read it")]})

    tool_message = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert tool_message.status == "error"
    assert result["messages"][-1].content == "I could not read that."
