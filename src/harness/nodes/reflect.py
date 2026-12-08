"""reflect node: after the answer, saves durable facts from the turn to long-term memory.

One extra model call proposes 0-3 memories (config/prompts/memory_extract.md). Ordinary
ones are written through the memory server, which merges duplicates itself. Ones flagged
sensitive are not written: they go to `state.pending_writes`, and the confirm_writes
node asks the user first.

Skipped when the message is trivial or the memory server is not available. If the agent
saved something itself during the turn, the extraction is told so, so that it only adds
what was missed.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable, RunnableConfig
from langgraph.types import interrupt

from harness.nodes.common import is_trivial, last_human_index, message_text, thread_id
from harness.nodes.gate import normalize_decisions
from harness.observability import AuditLog
from harness.state import GraphOptions, GraphState
from harness.toolbox import Toolbox

logger = logging.getLogger(__name__)

MAX_MEMORIES = 3
NOTE_TYPES = ("fact", "preference", "decision", "project", "person")
WRITE_TOOLS = ("write_memory", "update_note")
_ARRAY = re.compile(r"\[.*\]", re.DOTALL)


def parse_candidates(text: str) -> list[dict[str, Any]]:
    """The model's reply -> clean memory candidates. Anything malformed is dropped."""
    match = _ARRAY.search(text)
    if not match:
        return []
    try:
        raw = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    candidates: list[dict[str, Any]] = []
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        content = str(item.get("content") or "").strip()
        if not title or not content:
            continue
        note_type = str(item.get("type") or "fact").strip().lower()
        candidates.append(
            {
                "title": title[:80],
                "content": content[:500],
                "type": note_type if note_type in NOTE_TYPES else "fact",
                "sensitive": item.get("sensitive") is True,
            }
        )
    return candidates[:MAX_MEMORIES]


def _saved_by_agent(turn: list[Any], toolbox: Toolbox) -> list[str]:
    """What the agent itself wrote to memory during this turn (its tool-call arguments)."""
    saved: list[str] = []
    for message in turn:
        if not isinstance(message, AIMessage):
            continue
        for call in message.tool_calls:
            info = toolbox.info(call["name"])
            if info is not None and info.server == "memory" and info.name in WRITE_TOOLS:
                args = call.get("args") or {}
                saved.append(str(args.get("content") or args.get("title") or "").strip())
    return [text for text in saved if text]


async def _write(
    toolbox: Toolbox,
    audit: AuditLog,
    candidate: dict[str, Any],
    thread: str | None,
    approval: str,
) -> dict[str, Any] | None:
    args = {**candidate, "source": f"thread:{thread or 'main'}"}
    try:
        result = await toolbox.call_json("memory", "write_memory", args)
        outcome = "ok"
    except Exception as exc:  # noqa: BLE001 - e.g. the vault refused a secret
        logger.warning("Could not save memory '%s': %s", candidate["title"], exc)
        result, outcome = None, "error"
    audit.record(
        tool="write_memory",
        server="memory",
        mode="allow" if approval == "auto" else "ask",
        approval=approval,
        args=args,
        outcome=outcome,
        thread=thread,
    )
    return result if isinstance(result, dict) else None


async def _log_daily(toolbox: Toolbox, saved: list[dict[str, Any]], thread: str | None) -> None:
    if not saved:
        return
    paths = ", ".join(str(item.get("path")) for item in saved)
    try:
        await toolbox.call_json(
            "memory", "append_daily", {"content": f"thread {thread or 'main'}: saved {paths}"}
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not append to the daily note: %s", exc)


def make_reflect_node(
    model: Runnable[Any, BaseMessage], toolbox: Toolbox, options: GraphOptions, audit: AuditLog
) -> Any:
    async def reflect(state: GraphState, config: RunnableConfig) -> dict[str, Any]:
        messages = state["messages"]
        start = last_human_index(messages)
        if start is None or toolbox.find("memory", "write_memory") is None:
            return {"pending_writes": []}
        turn = messages[start:]
        user_text = message_text(turn[0])
        answer = message_text(turn[-1]) if isinstance(turn[-1], AIMessage) else ""
        if is_trivial(user_text) or not answer:
            return {"pending_writes": []}
        request = f"User said:\n{user_text}\n\nAssistant replied:\n{answer}"
        already = _saved_by_agent(turn, toolbox)
        if already:
            listed = "\n".join(f"- {text}" for text in already)
            request += f"\n\nAlready saved this turn (do not repeat these):\n{listed}"

        try:
            response = await model.ainvoke(
                [
                    SystemMessage(content=options.memory_extract_prompt),
                    HumanMessage(content=request),
                ]
            )
        except Exception as exc:  # noqa: BLE001 - the answer is already given; never fail here
            logger.warning("Memory extraction failed: %s", exc)
            return {"pending_writes": []}

        thread = thread_id(config)
        saved: list[dict[str, Any]] = []
        pending: list[dict[str, Any]] = []
        for candidate in parse_candidates(message_text(response)):
            if candidate["sensitive"]:
                pending.append(candidate)
                continue
            result = await _write(toolbox, audit, candidate, thread, "auto")
            if result is not None:
                saved.append(result)
        await _log_daily(toolbox, saved, thread)
        return {"pending_writes": pending}

    return reflect


def make_confirm_writes_node(toolbox: Toolbox, audit: AuditLog) -> Any:
    async def confirm_writes(state: GraphState, config: RunnableConfig) -> dict[str, Any]:
        pending = state.get("pending_writes") or []
        if not pending:
            return {"pending_writes": []}
        info = toolbox.find("memory", "write_memory")
        requests: list[dict[str, Any]] = [
            {
                "id": f"memory-{index}",
                "tool": info.exposed_name if info else "write_memory",
                "server": "memory",
                "name": "write_memory",
                "args": candidate,
                "note": "The assistant wants to remember this and flagged it as sensitive.",
            }
            for index, candidate in enumerate(pending)
        ]
        answer = interrupt({"type": "approval", "requests": requests})
        decisions = normalize_decisions(answer, [request["id"] for request in requests])

        thread = thread_id(config)
        saved: list[dict[str, Any]] = []
        for request, candidate in zip(requests, pending, strict=True):
            decision = decisions[request["id"]]
            if decision["action"] == "deny":
                audit.record(
                    tool="write_memory",
                    server="memory",
                    mode="ask",
                    approval="denied",
                    args=candidate,
                    outcome="not_run",
                    thread=thread,
                )
                continue
            chosen = (
                {**candidate, **decision["args"]} if decision["action"] == "edit" else candidate
            )
            approval = "edited" if decision["action"] == "edit" else "approved"
            result = await _write(toolbox, audit, chosen, thread, approval)
            if result is not None:
                saved.append(result)
        await _log_daily(toolbox, saved, thread)
        return {"pending_writes": []}

    return confirm_writes
