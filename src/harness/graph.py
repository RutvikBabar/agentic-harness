"""StateGraph assembly.

    START -> recall -> [summarize] -> agent -+-(no tool calls)-> reflect -> [confirm_writes] -> END
                          ^                  |
                          |                  +-(tool calls)-> gate -> tools -+
                          +--------------------------------------------------+

- recall, summarize and reflect are optional (GraphOptions); the bare graph is
  agent <-> gate/tools, which is what unit tests use.
- gate pauses for the user's approval on every `ask` tool call. That needs a
  checkpointer, because the paused state has to be stored somewhere.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from harness.models import get_model
from harness.nodes.agent import make_agent_node
from harness.nodes.gate import make_gate_node
from harness.nodes.recall import make_recall_node
from harness.nodes.reflect import make_confirm_writes_node, make_reflect_node
from harness.nodes.summarize import make_summarize_node, needs_summary
from harness.nodes.tools import make_tools_node
from harness.observability import AuditLog
from harness.registry import ToolInfo
from harness.settings import ConfigError, Settings, get_settings
from harness.state import GraphOptions, GraphState
from harness.toolbox import Toolbox


def _load_prompt(settings: Settings, name: str) -> str:
    path = settings.config_dir / "prompts" / name
    if not path.is_file():
        raise ConfigError(f"Prompt not found: {path}")
    return path.read_text(encoding="utf-8")


def load_system_prompt(settings: Settings) -> str:
    return _load_prompt(settings, "system.md")


def load_memory_extract_prompt(settings: Settings) -> str:
    """Empty when the file is missing: reflect is then simply switched off."""
    path = settings.config_dir / "prompts" / "memory_extract.md"
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def build_graph(
    model: BaseChatModel,
    system_prompt: str,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    tools: Sequence[BaseTool] | None = None,
    *,
    infos: Sequence[ToolInfo] | None = None,
    options: GraphOptions | None = None,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Compile the graph around a given model.

    Tools come either as `infos` (from the registry, with their policy modes: `ask` tools
    then go through the approval gate) or as plain `tools` (all treated as `allow`).
    """
    opts = options or GraphOptions()
    toolbox = Toolbox(infos) if infos is not None else Toolbox.from_tools(list(tools or []))
    audit = AuditLog(opts.data_dir / "audit.jsonl" if opts.data_dir else None)
    has_tools = bool(toolbox.tools)
    use_recall = opts.recall and (
        toolbox.find("memory", "search_notes") is not None
        or toolbox.find("docs", "search_docs") is not None
    )
    use_reflect = (
        opts.reflect
        and bool(opts.memory_extract_prompt.strip())
        and toolbox.find("memory", "write_memory") is not None
    )

    builder = StateGraph(GraphState)
    bound = model.bind_tools(toolbox.tools) if has_tools else model
    builder.add_node("agent", make_agent_node(bound, system_prompt))

    # ---- before the agent: recall, then summarize if the history is too long
    first = "agent"
    if opts.summarize:
        builder.add_node("summarize", make_summarize_node(model, opts))
        builder.add_edge("summarize", "agent")

        def route_summarize(state: GraphState) -> str:
            return "summarize" if needs_summary(state, opts) else "agent"

        choices: dict[Hashable, str] = {"summarize": "summarize", "agent": "agent"}
        if use_recall:
            builder.add_conditional_edges("recall", route_summarize, choices)
        else:
            builder.add_conditional_edges(START, route_summarize, choices)
            first = ""
    if use_recall:
        builder.add_node("recall", make_recall_node(toolbox, opts))
        builder.add_edge(START, "recall")
        if not opts.summarize:
            builder.add_edge("recall", "agent")
    elif first:
        builder.add_edge(START, "agent")

    # ---- after the agent: tool loop, or wrap up
    after_answer = "reflect" if use_reflect else END

    def route_agent(state: GraphState) -> str:
        last = state["messages"][-1]
        return "gate" if isinstance(last, AIMessage) and last.tool_calls else after_answer

    if has_tools:
        builder.add_node("gate", make_gate_node(toolbox, audit))
        builder.add_node("tools", make_tools_node(toolbox, opts, audit))
        builder.add_conditional_edges(
            "agent", route_agent, {"gate": "gate", after_answer: after_answer}
        )
        builder.add_edge("gate", "tools")
        builder.add_edge("tools", "agent")
    else:
        builder.add_edge("agent", after_answer)

    if use_reflect:
        builder.add_node("reflect", make_reflect_node(model, toolbox, opts, audit))
        builder.add_node("confirm_writes", make_confirm_writes_node(toolbox, audit))

        def route_reflect(state: GraphState) -> str:
            return "confirm_writes" if state.get("pending_writes") else END

        builder.add_conditional_edges(
            "reflect", route_reflect, {"confirm_writes": "confirm_writes", END: END}
        )
        builder.add_edge("confirm_writes", END)

    return builder.compile(checkpointer=checkpointer)


def make_graph() -> CompiledStateGraph[Any, Any, Any, Any]:
    """Entry point for `langgraph dev` / LangGraph Studio (see langgraph.json).

    Studio supplies its own persistence, so no checkpointer is attached here.
    MCP tools need a running session, so this entry point has none until Phase 9
    adds the deployment config.
    """
    settings = get_settings()
    return build_graph(get_model(settings=settings), load_system_prompt(settings))
