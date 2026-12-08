"""Graph state shared by every node, plus the options that switch nodes on."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langgraph.graph import MessagesState


class GraphState(MessagesState, total=False):
    """Conversation messages plus what the other nodes keep between steps."""

    recalled: list[dict[str, Any]]  # memory + doc snippets found for the current turn
    pending_writes: list[dict[str, Any]]  # memories from reflect that still need approval
    summary: str  # rolling summary of messages that were compressed away
    token_estimate: int
    approvals: dict[str, str]  # tool_call_id -> approved | edited | denied (this turn)


@dataclass(frozen=True)
class GraphOptions:
    """Which optional nodes run, and their limits.

    The defaults give the bare loop (agent, gate, tools), which is what most tests want.
    `harness chat` turns everything on through `full_options`.
    """

    recall: bool = False
    reflect: bool = False
    summarize: bool = False
    recall_limit: int = 3  # top-N from memory and top-N from docs
    min_doc_score: float = 0.6  # doc hits below this similarity are not injected
    recall_snippet_chars: int = 400
    context_tokens: int = 8192  # the model's context window (num_ctx)
    summarize_at: float = 0.7  # summarize when the estimate passes this share of the window
    keep_recent_messages: int = 6
    # PLAN.md says 4000; raised so a docs search (up to ~6000 characters) is not cut.
    max_tool_output_chars: int = 8000
    tool_timeout_seconds: float = 120.0
    data_dir: Path | None = None  # where the audit log and saved tool outputs go
    memory_extract_prompt: str = ""


def full_options(
    data_dir: Path, memory_extract_prompt: str, context_tokens: int | None, *, reflect: bool = True
) -> GraphOptions:
    """Everything on: what the chat command uses."""
    return GraphOptions(
        recall=True,
        reflect=reflect,
        summarize=True,
        context_tokens=context_tokens or 8192,
        data_dir=data_dir,
        memory_extract_prompt=memory_extract_prompt,
    )
