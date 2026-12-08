"""Command line: `harness chat`, `harness doctor`, and placeholders for later phases."""

from __future__ import annotations

import asyncio
import re
from typing import Any

import typer
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from harness.graph import build_graph, load_system_prompt
from harness.memory.vault import Vault
from harness.models import get_model
from harness.observability import setup_logging
from harness.registry import list_server_tools, open_tools
from harness.settings import ConfigError, Settings, get_settings, load_yaml, resolve_profile

app = typer.Typer(
    help="Harness: a local-first, plug-and-play agent.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()

_THINK_BLOCK = re.compile(r"<think>.*?</think>\s*", re.DOTALL)

# In-chat commands that exist in the spec but need later phases.
_LATER_COMMANDS = {"/tools": 3, "/memory": 5, "/forget": 5, "/why": 8}


def visible_text(message: BaseMessage) -> str:
    """The text to show the user: joins content blocks and drops <think> sections."""
    content: Any = message.content
    if isinstance(content, list):
        parts = [
            block if isinstance(block, str) else str(block.get("text", ""))
            for block in content
            if isinstance(block, str) or block.get("type") == "text"
        ]
        content = "".join(parts)
    return _THINK_BLOCK.sub("", str(content)).strip()


def _fail(message: str) -> typer.Exit:
    console.print(f"[bold red]Error:[/] {escape(message)}")
    return typer.Exit(code=1)


def _not_yet(feature: str, phase: int) -> None:
    console.print(f"[yellow]{feature} is not built yet (arrives in Phase {phase} of PLAN.md).[/]")
    raise typer.Exit(code=1)


# --------------------------------------------------------------------------- chat


def _make_graph(
    settings: Settings,
    profile: str | None,
    checkpointer: InMemorySaver,
    tools: list[BaseTool],
) -> tuple[str, CompiledStateGraph[Any, Any, Any, Any]]:
    name, _ = resolve_profile(settings, profile)
    model: BaseChatModel = get_model(name, settings)
    return name, build_graph(model, load_system_prompt(settings), checkpointer, tools)


async def _chat_loop(thread: str, profile: str | None) -> None:
    settings = get_settings()
    setup_logging(settings.log_level)
    # Phase 1 keeps history in memory for the life of this process.
    # Phase 5 swaps in the SQLite checkpointer so threads survive restarts.
    checkpointer = InMemorySaver()
    # Fail on a bad profile before any MCP server is started.
    resolve_profile(settings, profile)
    async with open_tools(settings) as tools:
        await _converse(settings, thread, profile, checkpointer, tools)


async def _converse(
    settings: Settings,
    thread: str,
    profile: str | None,
    checkpointer: InMemorySaver,
    tools: list[BaseTool],
) -> None:
    name, graph = _make_graph(settings, profile, checkpointer, tools)

    console.print(
        f"[dim]profile: {name} | thread: {thread} | tools: {len(tools)} | /quit to exit[/]"
    )
    while True:
        try:
            text = console.input("[bold cyan]you>[/] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            break
        if not text:
            continue

        if text.startswith("/"):
            command, _, argument = text.partition(" ")
            argument = argument.strip()
            if command in ("/quit", "/exit"):
                break
            if command == "/thread":
                if not argument:
                    console.print(f"[dim]current thread: {thread}[/]")
                else:
                    thread = argument
                    console.print(f"[dim]switched to thread: {thread}[/]")
            elif command == "/model":
                if not argument:
                    console.print(f"[dim]current profile: {name}[/]")
                    continue
                try:
                    name, graph = _make_graph(settings, argument, checkpointer, tools)
                    console.print(f"[dim]switched to profile: {name}[/]")
                except ConfigError as exc:
                    console.print(f"[red]{escape(str(exc))}[/]")
            elif command in _LATER_COMMANDS:
                console.print(f"[yellow]{command} arrives in Phase {_LATER_COMMANDS[command]}.[/]")
            else:
                console.print(f"[red]Unknown command: {escape(command)}[/]")
            continue

        try:
            with console.status("thinking..."):
                result = await graph.ainvoke(
                    {"messages": [HumanMessage(content=text)]},
                    config={"configurable": {"thread_id": thread}},
                )
        except Exception as exc:  # noqa: BLE001 - keep the session alive on model errors
            console.print(f"[red]Model call failed:[/] {escape(str(exc))}")
            continue
        console.print(f"[bold green]harness>[/] {escape(visible_text(result['messages'][-1]))}")


@app.command()
def chat(
    thread: str = typer.Option("main", "--thread", help="Conversation thread id."),
    profile: str | None = typer.Option(
        None, "--profile", help="Model profile from config/models.yaml."
    ),
) -> None:
    """Chat with the agent."""
    try:
        asyncio.run(_chat_loop(thread, profile))
    except ConfigError as exc:
        raise _fail(str(exc)) from exc
    except BaseExceptionGroup as group:
        # A stdio MCP server that fails to start surfaces as an exception group.
        first = group.exceptions[0]
        raise _fail(f"An MCP server failed: {first}. Run `harness doctor` for details.") from group


# ------------------------------------------------------------------------- doctor


def _check_model(settings: Settings, profile: str | None) -> tuple[bool, str]:
    try:
        name, prof = resolve_profile(settings, profile)
        model = get_model(name, settings)
        reply = model.invoke("Reply with the single word: OK")
    except Exception as exc:  # noqa: BLE001 - doctor reports every failure, it never crashes
        return False, str(exc).splitlines()[0][:200]
    answer = visible_text(reply)[:40] or "(empty reply)"
    return True, f"{name} ({prof.provider}:{prof.model}) answered: {answer}"


@app.command()
def doctor(
    profile: str | None = typer.Option(None, "--profile", help="Model profile to check."),
) -> None:
    """Check that config loads and the model is reachable."""
    settings = get_settings()
    rows: list[tuple[str, str, str]] = []  # (status, check, detail)
    failed = False

    for filename in ("models.yaml", "servers.yaml", "policy.yaml"):
        try:
            load_yaml(settings.config_dir / filename)
            rows.append(("ok", f"config/{filename}", "parses"))
        except ConfigError as exc:
            rows.append(("FAIL", f"config/{filename}", str(exc)))
            failed = True

    try:
        load_system_prompt(settings)
        rows.append(("ok", "system prompt", "config/prompts/system.md"))
    except ConfigError as exc:
        rows.append(("FAIL", "system prompt", str(exc)))
        failed = True

    ok, detail = _check_model(settings, profile)
    rows.append(("ok" if ok else "FAIL", "model reachable", detail))
    failed = failed or not ok

    try:
        vault = Vault(settings.vault_dir, auto_commit=False)
        vault.ensure_layout()
        probe = vault.root / "_meta" / ".doctor-probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        rows.append(("ok", "vault writable", str(vault.root)))
    except OSError as exc:
        rows.append(("FAIL", "vault writable", str(exc)))
        failed = True

    try:
        report = asyncio.run(list_server_tools(settings))
        if not report:
            rows.append(("skip", "MCP servers start", "none enabled in config/servers.yaml"))
        for server, outcome in report.items():
            if isinstance(outcome, Exception):
                rows.append(("FAIL", f"MCP server: {server}", str(outcome)[:200]))
                failed = True
            else:
                rows.append(("ok", f"MCP server: {server}", f"{len(outcome)} tools"))
    except ConfigError as exc:
        rows.append(("FAIL", "MCP servers start", str(exc)))
        failed = True

    rows.append(("skip", "docs indexed", "Phase 4"))

    table = Table(title="harness doctor")
    table.add_column("status")
    table.add_column("check")
    table.add_column("detail", overflow="fold")
    colors = {"ok": "green", "FAIL": "bold red", "skip": "dim"}
    for status, check, info in rows:
        table.add_row(f"[{colors[status]}]{status}[/]", check, escape(info))
    console.print(table)
    if failed:
        raise typer.Exit(code=1)


# ------------------------------------------------------------- later-phase commands


@app.command()
def tools() -> None:
    """List discovered tools and their policy mode (Phase 3)."""
    _not_yet("`harness tools`", 3)


@app.command()
def reindex() -> None:
    """Rebuild the reference-docs index (Phase 4)."""
    _not_yet("`harness reindex`", 4)


@app.command(name="eval")
def run_eval() -> None:
    """Run the eval suite (Phase 8)."""
    _not_yet("`harness eval`", 8)


if __name__ == "__main__":
    app()
