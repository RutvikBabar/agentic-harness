"""Small helpers shared by the nodes."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from harness.toolbox import content_text

_THINK_BLOCK = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
TRIVIAL_WORDS = 4  # shorter messages are greetings or commands: no recall, no reflect


def message_text(message: BaseMessage) -> str:
    """A message's visible text: content blocks joined, <think> sections dropped."""
    return _THINK_BLOCK.sub("", content_text(message.content)).strip()


def thread_id(config: RunnableConfig | None) -> str | None:
    value = ((config or {}).get("configurable") or {}).get("thread_id")
    return None if value is None else str(value)


def last_human_index(messages: list[AnyMessage]) -> int | None:
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], HumanMessage):
            return index
    return None


def last_ai_message(messages: list[AnyMessage]) -> AIMessage | None:
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            return message
    return None


def is_trivial(text: str) -> bool:
    stripped = text.strip()
    return not stripped or stripped.startswith("/") or len(stripped.split()) < TRIVIAL_WORDS


def estimate_tokens(messages: Sequence[BaseMessage], extra: str = "") -> int:
    """Rough size of the conversation: characters / 4, counting tool-call arguments."""
    chars = len(extra)
    for message in messages:
        chars += len(content_text(message.content))
        calls: Any = getattr(message, "tool_calls", None) or []
        chars += sum(
            len(str(call.get("args", ""))) + len(str(call.get("name", ""))) for call in calls
        )
    return chars // 4
