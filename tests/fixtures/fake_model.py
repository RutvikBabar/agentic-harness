"""A deterministic chat model for tests: no network, records what it was sent."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable


class RecordingFakeModel(BaseChatModel):
    """Replies "reply N" (or the next scripted reply) and keeps every prompt it received.

    A scripted reply is either plain text or a full AIMessage (use that for tool calls).
    """

    replies: list[Any] = []
    calls: list[list[BaseMessage]] = []
    bound_tools: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "recording-fake"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Runnable[Any, AIMessage]:
        self.bound_tools.extend(getattr(tool, "name", str(tool)) for tool in tools)
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.calls.append(list(messages))
        index = len(self.calls)
        reply = self.replies[index - 1] if index <= len(self.replies) else f"reply {index}"
        message = reply if isinstance(reply, AIMessage) else AIMessage(content=str(reply))
        return ChatResult(generations=[ChatGeneration(message=message)])


def make_fake_model(replies: list[Any] | None = None) -> RecordingFakeModel:
    # Fresh lists per instance: the class-level defaults must never be shared between tests.
    return RecordingFakeModel(replies=list(replies or []), calls=[], bound_tools=[])


def tool_call(name: str, **args: Any) -> AIMessage:
    """An AIMessage asking for one tool call."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{name}"}])
