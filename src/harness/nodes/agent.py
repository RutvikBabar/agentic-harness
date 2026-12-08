"""agent node: one LLM call over system prompt + summary + recalled context + messages."""

from __future__ import annotations

from typing import Any, Protocol

from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.runnables import Runnable

from harness.nodes.common import estimate_tokens
from harness.nodes.recall import format_recalled
from harness.state import GraphState


class AgentNode(Protocol):
    """A graph node: takes the state, returns the fields to update."""

    async def __call__(self, state: GraphState) -> dict[str, Any]: ...


def build_prompt(state: GraphState, system_prompt: str) -> list[BaseMessage]:
    """System prompt, then the rolling summary and recalled context (if any), then the
    conversation. Summary and recall are rebuilt each turn; they are never stored as
    messages, so they cannot pile up in the history."""
    system = system_prompt.strip()
    summary = state.get("summary")
    if summary:
        system = f"{system}\n\nSummary of the earlier conversation:\n{summary}"
    recalled = format_recalled(state.get("recalled") or [])
    if recalled:
        system = f"{system}\n\n{recalled}"
    return [SystemMessage(content=system), *state["messages"]]


def make_agent_node(model: Runnable[Any, BaseMessage], system_prompt: str) -> AgentNode:
    """`model` is a chat model, optionally already bound to tools."""

    async def agent(state: GraphState) -> dict[str, Any]:
        prompt = build_prompt(state, system_prompt)
        response = await model.ainvoke(prompt)
        return {"messages": [response], "token_estimate": estimate_tokens([*prompt, response])}

    return agent
