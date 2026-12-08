"""The real docs MCP server, started over stdio, as the agent uses it.

EMBED_MODEL=hash keeps these tests free of any model or network.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import BaseTool
from typer.testing import CliRunner

from harness import cli
from harness.docs.index import docs_index_from_settings
from harness.graph import build_graph
from harness.registry import expand_server_env, list_server_tools, open_tools
from harness.settings import Settings, get_settings
from tests.fixtures.fake_model import make_fake_model, tool_call
from tests.fixtures.make_pdf import write_pdf

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_TOOLS = ["list_docs", "read_doc", "reindex", "search_docs"]
SERVERS_YAML = """\
servers:
  docs:
    enabled: true
    transport: stdio
    command: python
    args: ["mcp_servers/docs_server.py"]
    env: {DOCS_PATH: "${DOCS_PATH}", CHROMA_PATH: "./data/chroma", EMBED_MODEL: "hash"}
"""
runner = CliRunner()


@pytest.fixture
def docs_project(project: Path) -> Settings:
    """The throwaway project with the real docs server enabled and one PDF dropped in."""
    (project / "config" / "servers.yaml").write_text(SERVERS_YAML, encoding="utf-8")
    (project / "mcp_servers").mkdir()
    shutil.copy(REPO_ROOT / "mcp_servers" / "docs_server.py", project / "mcp_servers")
    write_pdf(
        project / "docs" / "warranty.pdf",
        ["Acme Kettle Model K9.", "The Acme kettle warranty lasts 37 months from purchase."],
    )
    return get_settings()


def _by_name(tools: list[BaseTool]) -> dict[str, BaseTool]:
    return {tool.name.removeprefix("docs_"): tool for tool in tools}


def _text(result: Any) -> str:
    if isinstance(result, str):
        return result
    if isinstance(result, list):
        return "".join(
            block if isinstance(block, str) else str(block.get("text", "")) for block in result
        )
    return str(result)


def test_cli_and_server_agree_on_the_index_location(docs_project: Settings) -> None:
    env = expand_server_env("docs", docs_project)
    assert env == {
        "DOCS_PATH": str(docs_project.docs_dir),
        "CHROMA_PATH": "./data/chroma",
        "EMBED_MODEL": "hash",
    }
    index = docs_index_from_settings(docs_project)
    assert index.docs_dir == docs_project.docs_dir.resolve()
    assert index.chroma_dir == (docs_project.root / "data" / "chroma").resolve()
    assert index.embedder.name == "hash"
    assert expand_server_env("nope", docs_project) == {}


async def test_server_exposes_exactly_the_planned_tools(docs_project: Settings) -> None:
    async with open_tools(docs_project) as tools:
        assert sorted(tool.name for tool in tools) == [f"docs_{name}" for name in RAW_TOOLS]
        assert all(tool.description and len(tool.description) <= 200 for tool in tools)

    assert await list_server_tools(docs_project) == {"docs": RAW_TOOLS}


async def test_a_dropped_pdf_is_searchable_as_soon_as_the_server_starts(
    docs_project: Settings,
) -> None:
    async with open_tools(docs_project) as tools:
        t = _by_name(tools)

        listing = json.loads(_text(await t["list_docs"].ainvoke({})))
        assert [(doc["path"], doc["indexed"], doc["chunks"]) for doc in listing] == [
            ("warranty.pdf", True, 2)
        ]

        hits = json.loads(
            _text(await t["search_docs"].ainvoke({"query": "how long is the kettle warranty"}))
        )
        assert hits[0]["path"] == "warranty.pdf"
        assert hits[0]["location"] == "page 2, lines 1-1"
        assert "37 months" in hits[0]["text"]

        page = _text(await t["read_doc"].ainvoke({"path": "warranty.pdf"}))
        assert page.startswith("warranty.pdf (lines 1-4 of 4)")
        assert "[page 2]" in page and "37 months" in page


async def test_reindex_picks_up_new_changed_and_deleted_files(docs_project: Settings) -> None:
    docs = docs_project.docs_dir
    async with open_tools(docs_project) as tools:
        t = _by_name(tools)
        await t["list_docs"].ainvoke({})  # waits for the startup scan to finish
        (docs / "notes.md").write_text("# Notes\n\nThe office wifi is Quokka.\n", encoding="utf-8")

        stats = json.loads(_text(await t["reindex"].ainvoke({})))
        assert stats["indexed"] == ["notes.md"] and stats["unchanged"] == 1

        hits = json.loads(_text(await t["search_docs"].ainvoke({"query": "office wifi", "k": 1})))
        assert hits[0]["path"] == "notes.md" and hits[0]["heading"] == "Notes"

        (docs / "warranty.pdf").unlink()
        stats = json.loads(_text(await t["reindex"].ainvoke({})))
        assert stats["removed"] == ["warranty.pdf"] and stats["total_files"] == 1


async def test_server_refuses_to_read_outside_the_docs_folder(docs_project: Settings) -> None:
    (docs_project.root / "secret.md").write_text("do not leak", encoding="utf-8")

    async with open_tools(docs_project) as tools:
        t = _by_name(tools)
        for path, reason in (
            ("../secret.md", "'..' is not allowed in paths"),
            (str(docs_project.root / "secret.md"), "Absolute paths are not allowed"),
            ("../config/models.yaml", "'..' is not allowed in paths"),
        ):
            outcome = _text(await t["read_doc"].ainvoke({"path": path}))
            assert "Error executing tool read_doc" in outcome
            assert reason in outcome
            assert "do not leak" not in outcome


async def test_agent_answers_from_a_dropped_pdf_and_can_cite_it(docs_project: Settings) -> None:
    """Phase 4 acceptance, with a scripted model: the tool result carries the file to cite."""
    model = make_fake_model(
        [
            tool_call("docs_search_docs", query="kettle warranty length"),
            "The warranty lasts 37 months (warranty.pdf, page 2).",
        ]
    )

    async with open_tools(docs_project) as tools:
        graph = build_graph(model, "You are a test assistant.", None, tools)
        result = await graph.ainvoke(
            {"messages": [HumanMessage(content="How long is the kettle warranty?")]}
        )

    tool_message = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    evidence = json.loads(_text(tool_message.content))
    assert evidence[0]["path"] == "warranty.pdf"
    assert evidence[0]["location"].startswith("page 2")
    assert "37 months" in evidence[0]["text"]
    # The model's second turn saw that evidence before it answered.
    assert "warranty.pdf" in _text(model.calls[1][-1].content)
    assert result["messages"][-1].content == "The warranty lasts 37 months (warranty.pdf, page 2)."


# --------------------------------------------------------------------------- CLI


def test_harness_reindex_reports_what_it_did(docs_project: Settings) -> None:
    (docs_project.docs_dir / "broken.pdf").write_bytes(b"not a pdf")

    first = runner.invoke(cli.app, ["reindex"])
    assert first.exit_code == 0, first.output
    assert "1 indexed" in first.output and "1 skipped" in first.output
    assert "warranty.pdf" in first.output and "broken.pdf" in first.output
    assert "embedding model: hash" in first.output

    second = runner.invoke(cli.app, ["reindex"])
    assert second.exit_code == 0, second.output
    assert "0 indexed" in second.output and "1 unchanged" in second.output


def test_harness_reindex_explains_a_missing_embedding_model(
    docs_project: Settings,
) -> None:
    path = docs_project.config_dir / "servers.yaml"
    text = SERVERS_YAML.replace('EMBED_MODEL: "hash"', 'EMBED_MODEL: "no-such-model"')
    # Port 9 is the discard port: nothing answers there, so this cannot reach a real Ollama.
    text = text.replace("}\n", ', EMBED_BASE_URL: "http://127.0.0.1:9"}\n')
    path.write_text(text, encoding="utf-8")

    result = runner.invoke(cli.app, ["reindex"])

    assert result.exit_code == 1
    assert "ollama pull no-such-model" in result.output.replace("\n", " ")


def test_doctor_reports_how_much_is_indexed(
    docs_project: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "get_model", lambda *a, **k: make_fake_model())

    before = runner.invoke(cli.app, ["doctor"])
    assert before.exit_code == 0, before.output
    assert "docs indexed" in before.output and "MCP server: docs" in before.output

    runner.invoke(cli.app, ["reindex"])
    after = runner.invoke(cli.app, ["doctor"])
    assert "1 of 1 files indexed, 2 chunks" in after.output.replace("\n", " ")
