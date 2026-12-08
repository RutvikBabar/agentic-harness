"""The full Phase 5 graph against the real memory and docs servers, with a scripted model:
recall before the agent, reflect after it, summarize when the history is long.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from typer.testing import CliRunner

from harness import cli
from harness.graph import build_graph
from harness.memory.vault import Vault
from harness.registry import discover
from harness.settings import Settings, get_settings
from harness.state import GraphOptions
from tests.fixtures.fake_model import make_fake_model, tool_call

REPO_ROOT = Path(__file__).resolve().parents[2]
runner = CliRunner()
SERVERS_YAML = """\
servers:
  memory:
    enabled: true
    transport: stdio
    command: python
    args: ["mcp_servers/memory_server.py"]
    env: {VAULT_PATH: "${VAULT_PATH}"}
  docs:
    enabled: true
    transport: stdio
    command: python
    args: ["mcp_servers/docs_server.py"]
    env: {DOCS_PATH: "${DOCS_PATH}", CHROMA_PATH: "./data/chroma", EMBED_MODEL: "hash"}
"""
EXTRACT = "Reply with a JSON array of memories."


def _config(thread: str = "t1") -> dict[str, Any]:
    return {"configurable": {"thread_id": thread}}


def _say(text: str) -> dict[str, Any]:
    return {"messages": [HumanMessage(content=text)]}


@pytest.fixture
def full_project(project: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Real memory and docs servers; one note in the vault and one file in docs/."""
    (project / "config" / "servers.yaml").write_text(SERVERS_YAML, encoding="utf-8")
    (project / "config" / "prompts" / "memory_extract.md").write_text(EXTRACT, encoding="utf-8")
    (project / "mcp_servers").mkdir()
    for name in ("memory_server.py", "docs_server.py"):
        shutil.copy(REPO_ROOT / "mcp_servers" / name, project / "mcp_servers")
    for key in ("GIT_AUTHOR_NAME", "GIT_COMMITTER_NAME"):
        monkeypatch.setenv(key, "Test")
    for key in ("GIT_AUTHOR_EMAIL", "GIT_COMMITTER_EMAIL"):
        monkeypatch.setenv(key, "test@example.com")
    settings = get_settings()
    Vault(settings.vault_dir).write_memory(
        "Favourite tea", "User's favourite tea is Darjeeling.", "preference"
    )
    settings.docs_dir.mkdir(parents=True, exist_ok=True)
    (settings.docs_dir / "kettle.md").write_text(
        "# Kettle\n\nThe Acme kettle warranty lasts 37 months.\n", encoding="utf-8"
    )
    return settings


def _options(settings: Settings, **overrides: Any) -> GraphOptions:
    base: dict[str, Any] = {
        "recall": True,
        "min_doc_score": 0.15,  # the hash embedder scores lower than a real model
        "data_dir": settings.data_dir,
        "memory_extract_prompt": EXTRACT,
    }
    return GraphOptions(**{**base, **overrides})


def _notes(settings: Settings) -> dict[str, str]:
    root = settings.vault_dir / "Memory"
    return {p.name: p.read_text(encoding="utf-8") for p in root.rglob("*.md")}


# --------------------------------------------------------------------- recall


async def test_recall_puts_memory_and_docs_in_front_of_the_model(full_project: Settings) -> None:
    model = make_fake_model(["Darjeeling.", "37 months (kettle.md).", "Hello!"])
    async with discover(full_project) as infos:
        graph = build_graph(
            model, "SYSTEM", InMemorySaver(), infos=infos, options=_options(full_project)
        )

        tea = await graph.ainvoke(_say("What is my favourite tea?"), _config("a"))
        system = str(model.calls[0][0].content)
        assert "Relevant memory:\n- (Memory/Preferences/favourite-tea.md)" in system
        assert "Darjeeling" in system
        assert [item["kind"] for item in tea["recalled"]][0] == "memory"
        assert len(model.calls) == 1  # answered without a tool call: recall did the lookup

        kettle = await graph.ainvoke(_say("How long is the Acme kettle warranty?"), _config("b"))
        system = str(model.calls[1][0].content)
        assert "Relevant docs:\n- (kettle.md, lines 1-3)" in system and "37 months" in system
        assert {"kind": "doc", "path": "kettle.md"}.items() <= kettle["recalled"][-1].items()

        # A greeting triggers no lookup, and the previous turn's context does not linger.
        hello = await graph.ainvoke(_say("hello there"), _config("b"))
        assert hello["recalled"] == []
        assert "Relevant" not in str(model.calls[2][0].content)

    # Recalled context is rebuilt per turn, never stored as a message.
    assert [type(m).__name__ for m in hello["messages"]] == [
        "HumanMessage",
        "AIMessage",
        "HumanMessage",
        "AIMessage",
    ]


async def test_recall_is_off_unless_asked_for(full_project: Settings) -> None:
    model = make_fake_model(["I do not know."])
    async with discover(full_project) as infos:
        graph = build_graph(model, "SYSTEM", None, infos=infos)  # bare graph
        result = await graph.ainvoke(_say("What is my favourite tea?"))

    assert str(model.calls[0][0].content) == "SYSTEM"
    assert "recalled" not in result


# -------------------------------------------------------------------- reflect


async def test_reflect_saves_a_fact_after_the_answer(full_project: Settings) -> None:
    extraction = json.dumps(
        [{"title": "Home city", "content": "User lives in Pune.", "type": "fact"}]
    )
    model = make_fake_model(["Nice, Pune is lovely.", extraction])
    async with discover(full_project) as infos:
        graph = build_graph(
            model,
            "SYSTEM",
            InMemorySaver(),
            infos=infos,
            options=_options(full_project, recall=False, reflect=True),
        )
        result = await graph.ainvoke(_say("By the way, I live in Pune now."), _config())

    # The user sees the first reply; the extraction call is not part of the conversation.
    assert result["messages"][-1].content == "Nice, Pune is lovely."
    assert len(result["messages"]) == 2 and result["pending_writes"] == []
    assert [m.content for m in model.calls[1]] == [
        EXTRACT,
        "User said:\nBy the way, I live in Pune now.\n\nAssistant replied:\nNice, Pune is lovely.",
    ]
    note = _notes(full_project)["home-city.md"]
    assert "User lives in Pune." in note and "source: thread:t1" in note
    daily = next((full_project.vault_dir / "Daily").glob("*.md")).read_text(encoding="utf-8")
    assert "thread t1: saved Memory/Facts/home-city.md" in daily
    audit = (full_project.data_dir / "audit.jsonl").read_text(encoding="utf-8")
    assert '"tool": "write_memory"' in audit and "Pune" not in audit


async def test_reflect_skips_small_talk_and_knows_what_the_agent_already_saved(
    full_project: Settings,
) -> None:
    model = make_fake_model(
        [
            "Hi!",  # trivial message: no extraction call follows
            tool_call("memory_write_memory", title="Pet", content="User has a cat.", type="fact"),
            "Saved.",
            "[]",  # extraction is told what the agent saved, and adds nothing
            "Nothing to keep.",
            "[]",  # extraction ran and found nothing
        ]
    )
    async with discover(full_project) as infos:
        graph = build_graph(
            model,
            "SYSTEM",
            InMemorySaver(),
            infos=infos,
            options=_options(full_project, recall=False, reflect=True),
        )
        await graph.ainvoke(_say("hello"), _config())
        await graph.ainvoke(_say("Please remember that I have a cat."), _config())
        await graph.ainvoke(_say("What is the capital of France?"), _config())

    assert len(model.calls) == 6
    told = str(model.calls[3][1].content)
    assert "Already saved this turn (do not repeat these):\n- User has a cat." in told
    assert sorted(_notes(full_project)) == ["favourite-tea.md", "pet.md"]


async def test_a_sensitive_memory_waits_for_the_user(full_project: Settings) -> None:
    extraction = json.dumps(
        [
            {"title": "Health", "content": "User has asthma.", "type": "fact", "sensitive": True},
            {"title": "Inhaler brand", "content": "User uses a Ventolin inhaler.", "type": "fact"},
        ]
    )
    options = _options(full_project, recall=False, reflect=True)
    async with discover(full_project) as infos:
        # Approve.
        model = make_fake_model(["Take care.", extraction])
        graph = build_graph(model, "SYSTEM", InMemorySaver(), infos=infos, options=options)
        paused = await graph.ainvoke(_say("I have asthma and use a Ventolin inhaler."), _config())
        (request,) = paused["__interrupt__"][0].value["requests"]
        assert request["name"] == "write_memory" and request["args"]["title"] == "Health"
        assert "sensitive" in request["note"]
        # The ordinary memory is saved already; the sensitive one is not.
        assert "inhaler-brand.md" in _notes(full_project)
        assert "health.md" not in _notes(full_project)

        done = await graph.ainvoke(
            Command(resume={request["id"]: {"action": "approve"}}), _config()
        )
        assert "__interrupt__" not in done and done["pending_writes"] == []
        assert "sensitive: true" in _notes(full_project)["health.md"]

        # Deny, in a fresh thread, with a different note.
        other = json.dumps(
            [{"title": "Salary", "content": "User earns X.", "type": "fact", "sensitive": True}]
        )
        model = make_fake_model(["Understood.", other])
        graph = build_graph(model, "SYSTEM", InMemorySaver(), infos=infos, options=options)
        await graph.ainvoke(_say("My salary is X, keep that in mind."), _config("z"))
        await graph.ainvoke(Command(resume="deny"), _config("z"))
        assert "salary.md" not in _notes(full_project)


async def test_a_secret_proposed_by_reflect_is_refused_by_the_vault(full_project: Settings) -> None:
    fake_key = "sk-" + "a1B2c3D4" * 5  # assembled at runtime; not a real key
    extraction = json.dumps([{"title": "API key", "content": f"User's key is {fake_key}."}])
    model = make_fake_model(["I will not store that.", extraction])
    async with discover(full_project) as infos:
        graph = build_graph(
            model,
            "SYSTEM",
            InMemorySaver(),
            infos=infos,
            options=_options(full_project, recall=False, reflect=True),
        )
        result = await graph.ainvoke(_say(f"my api key is {fake_key} ok"), _config())

    assert result["messages"][-1].content == "I will not store that."  # the turn still ends well
    assert sorted(_notes(full_project)) == ["favourite-tea.md"]
    assert fake_key not in (full_project.data_dir / "audit.jsonl").read_text(encoding="utf-8")


# ------------------------------------------------------------------ summarize


async def test_a_long_conversation_is_summarized_and_trimmed() -> None:
    model = make_fake_model(
        [
            "answer one " + "a" * 400,
            "answer two " + "b" * 400,
            "SUMMARY: user asked two long questions.",  # the summarize call
            "answer three",
            "answer four",
        ]
    )
    options = GraphOptions(summarize=True, context_tokens=560, keep_recent_messages=1)
    graph = build_graph(model, "SYSTEM", InMemorySaver(), options=options)

    await graph.ainvoke(_say("first question " + "x" * 400), _config())
    await graph.ainvoke(_say("second question " + "y" * 400), _config())
    third = await graph.ainvoke(_say("third question"), _config())

    # Turn 3 was over budget: the two earlier turns were compressed before the agent ran.
    summarize_call = model.calls[2]
    assert "compress a conversation" in str(summarize_call[0].content)
    assert "User: first question" in str(summarize_call[1].content)
    assert "Assistant: answer two" in str(summarize_call[1].content)
    agent_call = model.calls[3]
    assert "Summary of the earlier conversation:\nSUMMARY: user asked" in str(agent_call[0].content)
    assert [m.content for m in agent_call[1:]] == ["third question"]
    assert third["summary"].startswith("SUMMARY:")
    assert [m.content for m in third["messages"]] == ["third question", "answer three"]

    # Under budget again: no further summarize call, and the summary is still in the prompt.
    await graph.ainvoke(_say("fourth question"), _config())
    assert len(model.calls) == 5
    assert "SUMMARY: user asked" in str(model.calls[4][0].content)


async def test_short_conversations_are_never_summarized() -> None:
    model = make_fake_model()
    graph = build_graph(
        model, "SYSTEM", InMemorySaver(), options=GraphOptions(summarize=True, context_tokens=8192)
    )
    for n in range(4):
        await graph.ainvoke(_say(f"question {n}"), _config())

    assert len(model.calls) == 4
    assert len(model.calls[3]) == 1 + 7  # system prompt + the whole history


# ------------------------------------------------------------------------ CLI


def test_chat_memory_and_forget_commands(
    full_project: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    extraction = json.dumps([{"title": "Home city", "content": "User lives in Pune."}])
    model = make_fake_model(["Darjeeling, as always.", "[]", "Lovely place.", extraction])
    monkeypatch.setattr(cli, "get_model", lambda *args, **kwargs: model)
    typed = (
        "/memory\n"
        "What is my favourite tea?\n"
        "/memory\n"
        "By the way I live in Pune.\n"
        "/forget Memory/Preferences/favourite-tea.md\n"
        "/forget ../outside.md\n"
        "/forget\n"
        "/quit\n"
    )
    result = runner.invoke(cli.app, ["chat"], input=typed, terminal_width=200)

    assert result.exit_code == 0, result.output
    assert "Nothing was recalled for the last message." in result.output
    assert "memory (Memory/Preferences/favourite-tea.md)" in result.output
    assert "Darjeeling, as always." in result.output and "Lovely place." in result.output
    assert "archived to _archive/Memory/Preferences/favourite-tea.md" in result.output
    assert "Could not forget ../outside.md" in result.output
    assert "Usage: /forget <path>" in result.output
    # reflect ran inside the chat: the new fact is in the vault, the forgotten one is not.
    assert sorted(_notes(full_project)) == ["home-city.md"]
    assert (full_project.vault_dir / "_archive/Memory/Preferences/favourite-tea.md").is_file()


def test_reflect_can_be_switched_off(
    full_project: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HARNESS_REFLECT", "false")
    model = make_fake_model(["Lovely place."])
    monkeypatch.setattr(cli, "get_model", lambda *args, **kwargs: model)
    result = runner.invoke(cli.app, ["chat"], input="By the way I live in Pune.\n/quit\n")

    assert result.exit_code == 0, result.output
    assert len(model.calls) == 1
    assert sorted(_notes(full_project)) == ["favourite-tea.md"]
