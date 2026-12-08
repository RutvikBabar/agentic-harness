"""summarize node: keeps a long conversation inside the model's context window.

When the conversation's estimated size passes 70% of the window, the older messages are
compressed into `state.summary` (one model call) and removed from the history. The most
recent messages are kept word for word.
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import Runnable, RunnableConfig

from harness.nodes.common import estimate_tokens, message_text
from harness.state import GraphOptions, GraphState

SUMMARY_PROMPT = (
    "You compress a conversation between a user and an assistant. Write a summary of at "
    "most 200 words that keeps: facts the user stated, decisions made, tasks still open, "
    "and results of actions already taken. Write plain sentences. Do not add anything "
    "that was not said. If an earlier summary is given, merge it in."
)
MAX_CHARS_PER_MESSAGE = 1500


def split_point(messages: list[AnyMessage], keep_recent: int) -> int:
    """Index where the kept tail starts. Always a user message, so a tool call is never
    separated from its result. 0 means there is nothing safe to summarize."""
    limit = len(messages) - keep_recent
    for index in range(min(limit, len(messages) - 1), 0, -1):
        if isinstance(messages[index], HumanMessage):
            return index
    # No user message early enough: fall back to the latest one, if it is not the first.
    for index in range(len(messages) - 1, 0, -1):
        if isinstance(messages[index], HumanMessage):
            return index
    return 0


def needs_summary(state: GraphState, options: GraphOptions) -> bool:
    messages = state["messages"]
    size = estimate_tokens(messages, state.get("summary") or "")
    over = size > options.summarize_at * options.context_tokens
    return over and split_point(messages, options.keep_recent_messages) > 0


def _transcript(messages: list[AnyMessage]) -> str:
    lines = []
    for message in messages:
        text = message_text(message)[:MAX_CHARS_PER_MESSAGE]
        if isinstance(message, HumanMessage):
            lines.append(f"User: {text}")
        elif isinstance(message, ToolMessage):
            lines.append(f"Tool result ({message.name}): {text}")
        elif isinstance(message, AIMessage):
            calls = ", ".join(call["name"] for call in message.tool_calls)
            lines.append(f"Assistant: {text}" + (f" [called: {calls}]" if calls else ""))
    return "\n".join(lines)


def make_summarize_node(model: Runnable[Any, BaseMessage], options: GraphOptions) -> Any:
    async def summarize(state: GraphState, config: RunnableConfig) -> dict[str, Any]:
        messages = state["messages"]
        cut = split_point(messages, options.keep_recent_messages)
        if cut <= 0:
            return {}
        old = messages[:cut]
        earlier = state.get("summary") or ""
        request = (f"Earlier summary:\n{earlier}\n\n" if earlier else "") + (
            f"Conversation to summarize:\n{_transcript(old)}"
        )
        response = await model.ainvoke(
            [SystemMessage(content=SUMMARY_PROMPT), HumanMessage(content=request)]
        )
        summary = message_text(response) or earlier
        if not summary:
            return {}  # never drop history without something to replace it
        return {
            "summary": summary,
            "messages": [RemoveMessage(id=m.id) for m in old if m.id],
            "token_estimate": estimate_tokens(messages[cut:], summary),
        }

    return summarize
