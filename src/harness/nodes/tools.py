"""tools node: runs the tool calls the gate let through.

- A failing tool becomes an error message the model can react to; it never ends the turn.
- An `ask` tool runs only if the gate recorded an approval for that exact call.
- Large outputs are truncated, with the full text saved under data/tool_outputs/.
- Every call is written to the audit log.
"""

from __future__ import annotations

import asyncio
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig

from harness.nodes.common import last_ai_message, thread_id
from harness.observability import AuditLog
from harness.state import GraphOptions, GraphState
from harness.toolbox import Toolbox, content_text


def _save_full_output(directory: Path | None, tool: str, text: str) -> str | None:
    if directory is None:
        return None
    try:
        directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        path = directory / f"{stamp}-{re.sub(r'[^A-Za-z0-9_-]', '_', tool)}.txt"
        path.write_text(text, encoding="utf-8")
        return path.name
    except OSError:
        return None


def truncate_output(message: ToolMessage, limit: int, directory: Path | None) -> ToolMessage:
    text = content_text(message.content)
    if len(text) <= limit:
        return message
    saved = _save_full_output(directory, message.name or "tool", text)
    where = f" Full output saved to data/tool_outputs/{saved}." if saved else ""
    note = f"\n[Output truncated: first {limit} of {len(text)} characters shown.{where}]"
    return message.model_copy(update={"content": text[:limit] + note})


def make_tools_node(toolbox: Toolbox, options: GraphOptions, audit: AuditLog) -> Any:
    outputs_dir = options.data_dir / "tool_outputs" if options.data_dir else None

    async def tools(state: GraphState, config: RunnableConfig) -> dict[str, Any]:
        messages = state["messages"]
        request = last_ai_message(messages)
        if request is None or not request.tool_calls:
            return {"approvals": {}}
        after = messages[messages.index(request) + 1 :]
        answered = {m.tool_call_id for m in after if isinstance(m, ToolMessage)}  # denied calls
        approvals = state.get("approvals") or {}
        valid = ", ".join(tool.name for tool in toolbox.tools) or "(none)"

        results: list[ToolMessage] = []
        for call in request.tool_calls:
            call_id, name = str(call["id"]), call["name"]
            if call_id in answered:
                continue
            info = toolbox.info(name)

            def error(text: str, call_id: str = call_id, name: str = name) -> ToolMessage:
                return ToolMessage(content=text, tool_call_id=call_id, name=name, status="error")

            def log(outcome: str, approval: str, call: Any = call, info: Any = info) -> None:
                audit.record(
                    tool=info.name if info else call["name"],
                    server=info.server if info else "",
                    mode=info.mode if info else "hidden",
                    approval=approval,
                    args=call.get("args"),
                    outcome=outcome,
                    thread=thread_id(config),
                )

            if info is None:
                results.append(error(f"Error: {name} is not a valid tool, try one of [{valid}]."))
                log("not_run", "auto")
                continue
            approval = approvals.get(call_id, "auto")
            if info.mode == "ask" and approval not in ("approved", "edited"):
                # Defence in depth: the gate should have asked. Never run it unapproved.
                results.append(error(f"Error: {name} needs the user's approval and was not run."))
                log("not_run", "denied")
                continue
            try:
                output = await asyncio.wait_for(
                    info.tool.ainvoke({**call, "type": "tool_call"}),
                    timeout=options.tool_timeout_seconds,
                )
            except TimeoutError:
                seconds = int(options.tool_timeout_seconds)
                results.append(error(f"Error: {name} timed out after {seconds} seconds."))
                log("timeout", approval)
                continue
            except Exception as exc:  # noqa: BLE001 - the model gets to react to the failure
                results.append(error(f"Error: {exc!r}\n Please fix your mistakes."))
                log("error", approval)
                continue
            if not isinstance(output, ToolMessage):
                output = ToolMessage(content=content_text(output), tool_call_id=call_id, name=name)
            results.append(truncate_output(output, options.max_tool_output_chars, outputs_dir))
            log("error" if output.status == "error" else "ok", approval)
        return {"messages": results, "approvals": {}}

    return tools
