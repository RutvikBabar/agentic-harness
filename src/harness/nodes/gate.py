"""gate node: pauses the graph until the user approves each side-effecting tool call.

For every tool call the model just asked for, policy decides:
- allow : passes straight through.
- ask   : the graph is interrupted with a preview (tool, arguments). The user answers
          approve, edit (change the arguments) or deny. Nothing runs before that answer.

A denied call is answered with a "User denied" tool message, so the model can adapt.
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

from harness.nodes.common import thread_id
from harness.observability import AuditLog
from harness.state import GraphState
from harness.toolbox import Toolbox

DENIED_TEXT = (
    "User denied this action, so it was NOT carried out. Do not retry it. "
    "Tell the user it was not done and ask how they want to proceed."
)
ACTIONS = ("approve", "edit", "deny")


def approval_request(call: dict[str, Any], toolbox: Toolbox) -> dict[str, Any]:
    info = toolbox.info(call["name"])
    return {
        "id": call["id"],
        "tool": call["name"],
        "server": info.server if info else "",
        "name": info.name if info else call["name"],
        "args": call.get("args") or {},
    }


def normalize_decisions(answer: Any, ids: list[str]) -> dict[str, dict[str, Any]]:
    """Whatever came back from the user -> {call id: {"action": ..., "args": ...}}.

    Accepts a single word for every call ("approve"), or a mapping per call id. Anything
    missing or unrecognised is a denial: when in doubt, nothing runs.
    """
    decisions: dict[str, dict[str, Any]] = {}
    for call_id in ids:
        raw: Any = answer.get(call_id) if isinstance(answer, dict) else answer
        if isinstance(raw, str):
            raw = {"action": raw}
        if not isinstance(raw, dict) or raw.get("action") not in ACTIONS:
            raw = {"action": "deny"}
        if raw["action"] == "edit" and not isinstance(raw.get("args"), dict):
            raw = {"action": "deny"}
        decisions[call_id] = raw
    return decisions


def make_gate_node(toolbox: Toolbox, audit: AuditLog) -> Any:
    async def gate(state: GraphState, config: RunnableConfig) -> dict[str, Any]:
        last = state["messages"][-1]
        if not isinstance(last, AIMessage) or not last.tool_calls:
            return {"approvals": {}}
        asks: list[dict[str, Any]] = []
        for requested in last.tool_calls:
            info = toolbox.info(requested["name"])
            if info is not None and info.mode == "ask":
                asks.append({**requested, "id": str(requested["id"])})
        if not asks:
            return {"approvals": {}}

        requests = [approval_request(call, toolbox) for call in asks]
        # Execution stops here. It continues, from the top of this node, when the caller
        # resumes the graph with the user's answer.
        answer = interrupt({"type": "approval", "requests": requests})
        decisions = normalize_decisions(answer, [call["id"] for call in asks])

        approvals: dict[str, str] = {}
        denied: list[ToolMessage] = []
        edited_args: dict[str, dict[str, Any]] = {}
        for call in asks:
            decision = decisions[call["id"]]
            info = toolbox.info(call["name"])
            if decision["action"] == "deny":
                approvals[call["id"]] = "denied"
                denied.append(
                    ToolMessage(content=DENIED_TEXT, tool_call_id=call["id"], name=call["name"])
                )
                audit.record(
                    tool=info.name if info else call["name"],
                    server=info.server if info else "",
                    mode="ask",
                    approval="denied",
                    args=call.get("args"),
                    outcome="not_run",
                    thread=thread_id(config),
                )
            elif decision["action"] == "edit":
                approvals[call["id"]] = "edited"
                edited_args[call["id"]] = decision["args"]
            else:
                approvals[call["id"]] = "approved"

        messages: list[Any] = []
        if edited_args:
            # Same message id: the reducer replaces the stored message, so the history
            # shows the arguments that were actually run.
            calls = [
                {**original, "args": edited_args.get(str(original["id"]), original["args"])}
                for original in last.tool_calls
            ]
            messages.append(last.model_copy(update={"tool_calls": calls}))
        messages.extend(denied)
        return {"messages": messages, "approvals": approvals}

    return gate
