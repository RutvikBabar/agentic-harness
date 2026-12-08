"""Logging setup and the tool-call audit log. Tracing arrives in Phase 8."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def setup_logging(level: str = "WARNING") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.WARNING),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # httpx logs every request to the model server at INFO; keep the chat readable.
    logging.getLogger("httpx").setLevel(logging.WARNING)


def args_hash(args: Any) -> str:
    """A short fingerprint of a tool call's arguments. The arguments themselves (email
    bodies, note text) are never written to the audit log."""
    canonical = json.dumps(args, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


class AuditLog:
    """Appends one JSON line per tool call to data/audit.jsonl.

    With no path it does nothing, so nodes can always call it.
    """

    def __init__(self, path: Path | None) -> None:
        self.path = path

    def record(
        self,
        *,
        tool: str,
        server: str,
        mode: str,
        approval: str,
        args: Any,
        outcome: str,
        thread: str | None = None,
    ) -> None:
        if self.path is None:
            return
        entry = {
            "ts": datetime.now(UTC).isoformat(timespec="seconds"),
            "thread": thread,
            "server": server,
            "tool": tool,
            "mode": mode,
            "approval": approval,  # auto | approved | edited | denied
            "outcome": outcome,  # ok | error | timeout | not_run
            "args_hash": args_hash(args),
        }
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry) + "\n")
        except OSError as exc:  # the audit log must never break a conversation
            logger.warning("Could not write audit log: %s", exc)
