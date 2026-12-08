"""Phase 5 acceptance: an `ask` tool pauses the graph, resumes after approval, and a
denial is handled gracefully. Uses stand-in GitHub and Outlook servers and a scripted model.
"""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command
from typer.testing import CliRunner

from harness import cli
from harness.graph import build_graph
from harness.nodes.gate import DENIED_TEXT, normalize_decisions
from harness.nodes.tools import make_tools_node
from harness.observability import AuditLog, args_hash
from harness.registry import discover
from harness.settings import Settings, get_settings
from harness.state import GraphOptions
from harness.toolbox import Toolbox, content_text
from tests.fixtures.fake_model import make_fake_model, tool_call
from tests.integration.test_registry import POLICY_YAML, REPO_ROOT, _servers_yaml

runner = CliRunner()
CONFIG: dict[str, Any] = {"configurable": {"thread_id": "t1"}}


@pytest.fixture
def stub_project(project: Path) -> Settings:
    shutil.copy(REPO_ROOT / "tests" / "fixtures" / "stub_server.py", project)
    (project / "config" / "servers.yaml").write_text(_servers_yaml(), encoding="utf-8")
    (project / "config" / "policy.yaml").write_text(POLICY_YAML, encoding="utf-8")
    return get_settings()


def _ask(text: str = "open an issue") -> dict[str, Any]:
    return {"messages": [HumanMessage(content=text)]}


def _tool_messages(result: dict[str, Any]) -> list[ToolMessage]:
    return [m for m in result["messages"] if isinstance(m, ToolMessage)]


def _options(settings: Settings, **overrides: Any) -> GraphOptions:
    return GraphOptions(data_dir=settings.data_dir, **overrides)


def _audit(settings: Settings) -> list[dict[str, Any]]:
    path = settings.data_dir / "audit.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# ----------------------------------------------------------------- pause and resume


async def test_an_ask_tool_pauses_before_anything_runs(stub_project: Settings) -> None:
    model = make_fake_model([tool_call("github_create_issue", text="Add evals"), "Created."])
    async with discover(stub_project) as infos:
        graph = build_graph(model, "system", InMemorySaver(), infos=infos)
        result = await graph.ainvoke(_ask(), CONFIG)

        (pause,) = result["__interrupt__"]
        assert pause.value == {
            "type": "approval",
            "requests": [
                {
                    "id": "call_github_create_issue",
                    "tool": "github_create_issue",
                    "server": "github",
                    "name": "create_issue",
                    "args": {"text": "Add evals"},
                }
            ],
        }
        assert _tool_messages(result) == []  # the tool has not run
        assert len(model.calls) == 1  # and the model has not been called again
        state = await graph.aget_state(CONFIG)
        assert state.next == ("gate",)


async def test_approval_resumes_and_runs_the_tool(stub_project: Settings) -> None:
    model = make_fake_model([tool_call("github_create_issue", text="Add evals"), "Created."])
    async with discover(stub_project) as infos:
        graph = build_graph(
            model, "system", InMemorySaver(), infos=infos, options=_options(stub_project)
        )
        await graph.ainvoke(_ask(), CONFIG)
        result = await graph.ainvoke(
            Command(resume={"call_github_create_issue": {"action": "approve"}}), CONFIG
        )

    assert "__interrupt__" not in result
    (message,) = _tool_messages(result)
    assert content_text(message.content) == "create_issue called with 'Add evals'"
    assert result["messages"][-1].content == "Created."
    assert _audit(stub_project) == [
        {
            "ts": _audit(stub_project)[0]["ts"],
            "thread": "t1",
            "server": "github",
            "tool": "create_issue",
            "mode": "ask",
            "approval": "approved",
            "outcome": "ok",
            "args_hash": args_hash({"text": "Add evals"}),
        }
    ]


async def test_denial_is_handled_gracefully(stub_project: Settings) -> None:
    model = make_fake_model(
        [tool_call("outlook_send_mail", text="secret plans"), "Okay, I did not send it."]
    )
    async with discover(stub_project) as infos:
        graph = build_graph(
            model, "system", InMemorySaver(), infos=infos, options=_options(stub_project)
        )
        await graph.ainvoke(_ask("email the plans"), CONFIG)
        result = await graph.ainvoke(Command(resume="deny"), CONFIG)

    (message,) = _tool_messages(result)
    assert message.content == DENIED_TEXT
    assert "send_mail called" not in str(result["messages"])  # the tool never ran
    # The model saw the denial and got to answer.
    assert content_text(model.calls[1][-1].content) == DENIED_TEXT
    assert result["messages"][-1].content == "Okay, I did not send it."
    (entry,) = _audit(stub_project)
    assert (entry["approval"], entry["outcome"]) == ("denied", "not_run")
    assert "secret plans" not in json.dumps(entry)  # arguments are hashed, never logged


async def test_edit_runs_the_tool_with_the_users_arguments(stub_project: Settings) -> None:
    model = make_fake_model([tool_call("github_create_issue", text="tpyo"), "Created."])
    async with discover(stub_project) as infos:
        graph = build_graph(
            model, "system", InMemorySaver(), infos=infos, options=_options(stub_project)
        )
        await graph.ainvoke(_ask(), CONFIG)
        decision = {"action": "edit", "args": {"text": "typo fixed"}}
        result = await graph.ainvoke(Command(resume={"call_github_create_issue": decision}), CONFIG)

    (message,) = _tool_messages(result)
    assert content_text(message.content) == "create_issue called with 'typo fixed'"
    # The stored request shows what was actually run, and there is still only one of it.
    requests = [m for m in result["messages"] if isinstance(m, AIMessage) and m.tool_calls]
    assert [m.tool_calls[0]["args"] for m in requests] == [{"text": "typo fixed"}]
    assert _audit(stub_project)[0]["approval"] == "edited"


async def test_allowed_calls_run_while_only_the_ask_call_waits(stub_project: Settings) -> None:
    both = AIMessage(
        content="",
        tool_calls=[
            {"name": "github_list_issues", "args": {"text": "open"}, "id": "read-1"},
            {"name": "github_merge_pull_request", "args": {"text": "#7"}, "id": "write-1"},
        ],
    )
    model = make_fake_model([both, "Listed, not merged."])
    async with discover(stub_project) as infos:
        graph = build_graph(
            model, "system", InMemorySaver(), infos=infos, options=_options(stub_project)
        )
        paused = await graph.ainvoke(_ask("list and merge"), CONFIG)
        # Only the write is put to the user; nothing has run yet, not even the read.
        assert [r["id"] for r in paused["__interrupt__"][0].value["requests"]] == ["write-1"]
        assert _tool_messages(paused) == []

        result = await graph.ainvoke(Command(resume={"write-1": {"action": "deny"}}), CONFIG)

    by_id = {m.tool_call_id: content_text(m.content) for m in _tool_messages(result)}
    assert by_id == {"write-1": DENIED_TEXT, "read-1": "list_issues called with 'open'"}
    assert {(e["tool"], e["approval"], e["outcome"]) for e in _audit(stub_project)} == {
        ("merge_pull_request", "denied", "not_run"),
        ("list_issues", "auto", "ok"),
    }


async def test_allow_tools_never_pause(stub_project: Settings) -> None:
    model = make_fake_model([tool_call("github_list_issues", text="open"), "Two."])
    async with discover(stub_project) as infos:
        graph = build_graph(model, "system", InMemorySaver(), infos=infos)
        result = await graph.ainvoke(_ask("issues?"), CONFIG)

    assert "__interrupt__" not in result
    assert result["messages"][-1].content == "Two."


async def test_hidden_and_unknown_tools_are_errors_not_side_effects(
    stub_project: Settings,
) -> None:
    model = make_fake_model(
        [tool_call("github_fork_repository", text="x"), tool_call("made_up", text="y"), "Sorry."]
    )
    async with discover(stub_project) as infos:
        graph = build_graph(model, "system", InMemorySaver(), infos=infos)
        result = await graph.ainvoke(_ask("fork it"), CONFIG)

    messages = _tool_messages(result)
    assert [m.status for m in messages] == ["error", "error"]
    assert all("is not a valid tool" in str(m.content) for m in messages)
    assert "github_fork_repository" not in model.bound_tools


async def test_a_pause_survives_a_restart(stub_project: Settings) -> None:
    """The paused state is on disk: a new process can pick up the approval."""
    database = str(stub_project.data_dir / "checkpoints.sqlite")
    stub_project.data_dir.mkdir(parents=True, exist_ok=True)
    first = make_fake_model([tool_call("github_create_issue", text="Add evals")])
    async with AsyncSqliteSaver.from_conn_string(database) as saver, discover(stub_project) as i:
        await build_graph(first, "system", saver, infos=i).ainvoke(_ask(), CONFIG)

    second = make_fake_model(["Created after restart."])
    async with AsyncSqliteSaver.from_conn_string(database) as saver, discover(stub_project) as i:
        graph = build_graph(second, "system", saver, infos=i)
        state = await graph.aget_state(CONFIG)
        assert state.interrupts[0].value["requests"][0]["name"] == "create_issue"
        result = await graph.ainvoke(Command(resume="approve"), CONFIG)

    assert content_text(_tool_messages(result)[0].content) == "create_issue called with 'Add evals'"
    assert result["messages"][-1].content == "Created after restart."


# ------------------------------------------------------------------- decisions


def test_anything_unclear_is_a_denial() -> None:
    ids = ["a", "b", "c", "d"]
    answer = {
        "a": {"action": "approve"},
        "b": {"action": "launch"},
        "c": {"action": "edit", "args": "not a mapping"},
    }
    assert normalize_decisions(answer, ids) == {
        "a": {"action": "approve"},
        "b": {"action": "deny"},
        "c": {"action": "deny"},
        "d": {"action": "deny"},
    }
    assert normalize_decisions(None, ["a"]) == {"a": {"action": "deny"}}
    assert normalize_decisions("approve", ["a", "b"]) == {
        "a": {"action": "approve"},
        "b": {"action": "approve"},
    }


async def test_tools_node_refuses_an_ask_tool_with_no_recorded_approval(
    stub_project: Settings,
) -> None:
    """Defence in depth: even if the gate were skipped, the tool does not run."""
    request = tool_call("github_create_issue", text="x")
    async with discover(stub_project) as infos:
        node = make_tools_node(Toolbox(infos), GraphOptions(), AuditLog(None))
        unapproved = await node({"messages": [request]}, CONFIG)
        approved = await node(
            {"messages": [request], "approvals": {"call_github_create_issue": "approved"}}, CONFIG
        )

    assert unapproved["messages"][0].status == "error"
    assert "needs the user's approval" in unapproved["messages"][0].content
    assert content_text(approved["messages"][0].content) == "create_issue called with 'x'"


# ----------------------------------------------------------- output cap and timeout


async def test_large_outputs_are_truncated_and_saved(stub_project: Settings) -> None:
    model = make_fake_model([tool_call("github_get_issue", text="z" * 20000), "Long."])
    async with discover(stub_project) as infos:
        graph = build_graph(
            model,
            "system",
            None,
            infos=infos,
            options=_options(stub_project, max_tool_output_chars=500),
        )
        result = await graph.ainvoke(_ask("show issue"))

    (message,) = _tool_messages(result)
    text = str(message.content)
    assert text.startswith("get_issue called with 'zzz")
    assert "[Output truncated: first 500 of 20024 characters shown." in text
    assert len(text) < 700
    (saved,) = (stub_project.data_dir / "tool_outputs").iterdir()
    assert saved.name in text
    assert len(saved.read_text(encoding="utf-8")) == 20024


async def test_a_slow_tool_times_out_instead_of_hanging() -> None:
    @tool
    async def slow(text: str) -> str:
        """Takes far too long."""
        await asyncio.sleep(5)
        return text

    model = make_fake_model([tool_call("slow", text="x"), "It timed out."])
    graph = build_graph(
        model, "system", None, [slow], options=GraphOptions(tool_timeout_seconds=0.05)
    )
    result = await graph.ainvoke(_ask("go"))

    (message,) = _tool_messages(result)
    assert message.status == "error" and "timed out" in str(message.content)
    assert result["messages"][-1].content == "It timed out."


# ------------------------------------------------------------------------- CLI


def _chat(model: Any, monkeypatch: pytest.MonkeyPatch, typed: str) -> str:
    monkeypatch.setattr(cli, "get_model", lambda *args, **kwargs: model)
    result = runner.invoke(cli.app, ["chat"], input=typed, terminal_width=200)
    assert result.exit_code == 0, result.output
    return result.output


def test_chat_asks_for_approval_and_runs_on_yes(
    stub_project: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = make_fake_model([tool_call("github_create_issue", text="Add evals"), "Created it."])
    output = _chat(model, monkeypatch, "please open an issue\na\n/quit\n")

    assert "APPROVAL NEEDED  github.create_issue" in output
    assert "text: Add evals" in output
    assert "approved" in output and "Created it." in output
    assert _audit(stub_project)[0]["approval"] == "approved"


def test_chat_denial_and_edit(stub_project: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    model = make_fake_model(
        [
            tool_call("outlook_send_mail", text="hi"),
            "Not sent.",
            tool_call("github_create_issue", text="old"),
            "Created.",
        ]
    )
    typed = (
        'send the mail now\nd\nopen an issue please\nx\ne\nnot json\ne\n{"text": "new"}\n/quit\n'
    )
    output = _chat(model, monkeypatch, typed)

    assert "denied" in output and "Not sent." in output
    assert "Type a, e or d." in output and "Not valid JSON" in output
    assert "approved with your changes" in output and "Created." in output
    assert [e["approval"] for e in _audit(stub_project)] == ["denied", "edited"]
    assert _audit(stub_project)[1]["args_hash"] == args_hash({"text": "new"})


def test_closing_the_chat_at_the_prompt_counts_as_a_denial(
    stub_project: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = make_fake_model([tool_call("github_create_issue", text="Add evals"), "Not done."])
    output = _chat(model, monkeypatch, "open an issue please\n")  # input ends at the prompt

    assert "no answer: denied" in output
    assert _audit(stub_project)[0]["approval"] == "denied"


async def test_a_thread_left_mid_approval_is_offered_again_by_the_chat(
    stub_project: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As if the process was killed while the approval prompt was showing."""
    stub_project.data_dir.mkdir(parents=True, exist_ok=True)
    database = str(cli.checkpoint_path(stub_project))
    killed = make_fake_model([tool_call("github_merge_pull_request", text="#7")])
    config = {"configurable": {"thread_id": "killed"}}
    async with AsyncSqliteSaver.from_conn_string(database) as saver, discover(stub_project) as i:
        await build_graph(killed, "system", saver, infos=i).ainvoke(_ask("merge it"), config)

    resumed = make_fake_model(["Merged."])
    monkeypatch.setattr(cli, "get_model", lambda *args, **kwargs: resumed)
    result = await asyncio.to_thread(
        runner.invoke, cli.app, ["chat", "--thread", "killed"], input="a\n/quit\n"
    )

    assert result.exit_code == 0, result.output
    assert "waiting on an approval from earlier" in result.output
    assert "APPROVAL NEEDED  github.merge_pull_request" in result.output
    assert "Merged." in result.output


def test_chat_history_survives_a_restart(
    stub_project: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = make_fake_model(["Noted."])
    _chat(first, monkeypatch, "my name is Rutvik\n/quit\n")

    second = make_fake_model(["Rutvik."])
    output = _chat(second, monkeypatch, "what is my name?\n/quit\n")

    assert "continuing thread 'main' (2 earlier messages)" in output
    assert [m.content for m in second.calls[0]][1:] == [
        "my name is Rutvik",
        "Noted.",
        "what is my name?",
    ]
