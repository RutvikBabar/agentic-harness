"""A deterministic chat model for tests: no network, records what it was sent."""

from __future__ import annotations

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class RecordingFakeModel(BaseChatModel):
    """Replies "reply N" (or the next scripted reply) and keeps every prompt it received."""

    replies: list[str] = []
    calls: list[list[BaseMessage]] = []

    @property
    def _llm_type(self) -> str:
        return "recording-fake"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.calls.append(list(messages))
        index = len(self.calls)
        text = self.replies[index - 1] if index <= len(self.replies) else f"reply {index}"
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


def make_fake_model(replies: list[str] | None = None) -> RecordingFakeModel:
    # Fresh lists per instance: the class-level defaults must never be shared between tests.
    return RecordingFakeModel(replies=list(replies or []), calls=[])
