"""Logging setup. Tracing and the audit log arrive in Phase 8."""

from __future__ import annotations

import logging


def setup_logging(level: str = "WARNING") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.WARNING),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # httpx logs every request to the model server at INFO; keep the chat readable.
    logging.getLogger("httpx").setLevel(logging.WARNING)
