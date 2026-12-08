"""StateGraph assembly.

Phase 1: START -> agent -> END.
Later phases add recall, gate, tools, reflect and summarize around the same agent node.
"""

from __future__ import annotations

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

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
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Compile the graph around a given model. Pass a checkpointer to keep per-thread history."""
    builder = StateGraph(GraphState)
    builder.add_node("agent", make_agent_node(model, system_prompt))
    builder.add_edge(START, "agent")
    builder.add_edge("agent", END)
    return builder.compile(checkpointer=checkpointer)


def make_graph() -> CompiledStateGraph[Any, Any, Any, Any]:
    """Entry point for `langgraph dev` / LangGraph Studio (see langgraph.json).

    Studio supplies its own persistence, so no checkpointer is attached here.
    """
    settings = get_settings()
    return build_graph(get_model(settings=settings), load_system_prompt(settings))
