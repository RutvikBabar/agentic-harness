"""StateGraph assembly.

Phase 1: START -> agent -> END.
Phase 2: when tools are supplied, the agent can call them and loop:
         START -> agent -(tool calls)-> tools -> agent -> ... -> END
Later phases add recall, gate, reflect and summarize around the same nodes.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from harness.models import get_model
from harness.nodes.agent import make_agent_node
from harness.settings import ConfigError, Settings, get_settings
from harness.state import GraphState


def load_system_prompt(settings: Settings) -> str:
    path = settings.config_dir / "prompts" / "system.md"
    if not path.is_file():
        raise ConfigError(f"System prompt not found: {path}")
    return path.read_text(encoding="utf-8")


def build_graph(
    model: BaseChatModel,
    system_prompt: str,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    tools: Sequence[BaseTool] | None = None,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Compile the graph around a given model.

    Pass a checkpointer to keep per-thread history, and tools to let the agent call them.
    """
    tool_list = list(tools or [])
    builder = StateGraph(GraphState)
    if tool_list:
        builder.add_node("agent", make_agent_node(model.bind_tools(tool_list), system_prompt))
        # handle_tool_errors: a failing tool becomes a message the model can react to,
        # instead of crashing the turn.
        builder.add_node("tools", ToolNode(tool_list, handle_tool_errors=True))
        builder.add_edge(START, "agent")
        builder.add_conditional_edges("agent", tools_condition)
        builder.add_edge("tools", "agent")
    else:
        builder.add_node("agent", make_agent_node(model, system_prompt))
        builder.add_edge(START, "agent")
        builder.add_edge("agent", END)
    return builder.compile(checkpointer=checkpointer)


def make_graph() -> CompiledStateGraph[Any, Any, Any, Any]:
    """Entry point for `langgraph dev` / LangGraph Studio (see langgraph.json).

    Studio supplies its own persistence, so no checkpointer is attached here.
    MCP tools need a running session, so this entry point has none until Phase 9
    adds the deployment config.
    """
    settings = get_settings()
    return build_graph(get_model(settings=settings), load_system_prompt(settings))
