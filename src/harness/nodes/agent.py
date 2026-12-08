"""agent node: one LLM call over system prompt + summary + recent messages."""

from __future__ import annotations

from typing import Any, Protocol

from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.runnables import Runnable

from harness.state import GraphState


class AgentNode(Protocol):
    """A graph node: takes the state, returns the fields to update."""

    async def __call__(self, state: GraphState) -> dict[str, Any]: ...


def build_prompt(state: GraphState, system_prompt: str) -> list[BaseMessage]:
    """System prompt first, then the rolling summary (if any), then the conversation."""
    system = system_prompt.strip()
    summary = state.get("summary")
    if summary:
        system = f"{system}\n\nSummary of the earlier conversation:\n{summary}"
    return [SystemMessage(content=system), *state["messages"]]


def make_agent_node(model: Runnable[Any, BaseMessage], system_prompt: str) -> AgentNode:
    """`model` is a chat model, optionally already bound to tools."""

    async def agent(state: GraphState) -> dict[str, Any]:
        response = await model.ainvoke(build_prompt(state, system_prompt))
        return {"messages": [response]}

    return agent
