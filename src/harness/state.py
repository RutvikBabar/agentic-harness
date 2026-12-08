"""Graph state shared by every node."""

from __future__ import annotations

from typing import Any

from langgraph.graph import MessagesState


class GraphState(MessagesState, total=False):
    """Conversation messages plus the fields later phases fill in.

    Only `messages` is used in Phase 1. The rest are declared now so the state
    shape does not change (and invalidate checkpoints) as nodes are added.
    """

    recalled: list[dict[str, Any]]  # memory + doc snippets injected this turn (Phase 5)
    pending_writes: list[dict[str, Any]]  # candidate memories from reflect (Phase 5)
    summary: str  # rolling conversation summary (Phase 5)
    token_estimate: int
