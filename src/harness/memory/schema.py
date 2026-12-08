"""Note frontmatter: the model, plus parsing and serialising of `---` blocks."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator

NoteType = Literal["fact", "preference", "decision", "project", "person"]

# Note type -> folder under Memory/
TYPE_DIRS: dict[str, str] = {
    "fact": "Facts",
    "preference": "Preferences",
    "decision": "Decisions",
    "project": "Projects",
    "person": "People",
}

_FRONTMATTER = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n?(.*)\Z", re.DOTALL)


class NoteFormatError(ValueError):
    """A note's frontmatter is missing or invalid."""


class NoteMeta(BaseModel):
    """Frontmatter of a memory note (PLAN.md section 7.2)."""

    id: str
    title: str
    type: NoteType
    created: datetime
    updated: datetime
    source: str = "thread:main"
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    sensitive: bool = False
    tags: list[str] = Field(default_factory=list)
    supersedes: str | None = None

    @field_validator("tags", mode="before")
    @classmethod
    def _clean_tags(cls, value: Any) -> Any:
        if value is None:
            return []
        if isinstance(value, str):
            value = value.split(",")
        seen: list[str] = []
        for tag in value:
            cleaned = str(tag).strip().lstrip("#").lower()
            if cleaned and cleaned not in seen:
                seen.append(cleaned)
        return seen


def slugify(text: str, max_length: int = 60) -> str:
    """Lowercase, hyphen-separated, safe as a filename on every platform."""
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:max_length].strip("-") or "note"


def serialize_note(meta: NoteMeta, body: str) -> str:
    data = meta.model_dump(mode="json", exclude_none=True)
    front = yaml.safe_dump(data, sort_keys=False, allow_unicode=True, default_flow_style=None)
    return f"---\n{front}---\n{body.strip()}\n"


def split_frontmatter(text: str) -> tuple[dict[str, Any] | None, str]:
    """Return (frontmatter mapping or None, body). Never raises on plain notes."""
    match = _FRONTMATTER.match(text)
    if not match:
        return None, text
    try:
        data = yaml.safe_load(match.group(1))
    except yaml.YAMLError:
        return None, text
    if not isinstance(data, dict):
        return None, text
    return data, match.group(2)


def parse_note(text: str) -> tuple[NoteMeta, str]:
    """Parse a memory note. Raises NoteFormatError if the frontmatter is unusable."""
    data, body = split_frontmatter(text)
    if data is None:
        raise NoteFormatError("Note has no valid frontmatter block")
    try:
        return NoteMeta.model_validate(data), body.strip()
    except ValueError as exc:
        raise NoteFormatError(f"Invalid note frontmatter: {exc}") from exc
