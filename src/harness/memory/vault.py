"""Vault IO: every read and write of the Obsidian vault goes through this class.

Safety rules (PLAN.md section 7.3):
- Paths are resolved and must stay inside the vault. `..`, absolute paths and symlinks
  that point outside are refused.
- Writes are confined to Memory/, Daily/ and Summaries/. Nothing else is ever written by a
  caller-supplied path; `_meta/index.md` and `_archive/` are written only by fixed code paths.
- Nothing is deleted. `archive_note` moves a note to `_archive/`.
- The vault is its own git repository and every change is committed, so it can be undone.
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path, PurePosixPath
from typing import Any

from harness.memory.schema import (
    TYPE_DIRS,
    NoteFormatError,
    NoteMeta,
    parse_note,
    serialize_note,
    slugify,
    split_frontmatter,
)

log = logging.getLogger(__name__)

WRITE_DIRS = ("Memory", "Daily", "Summaries")
SEARCH_DIRS = ("Memory", "Summaries")
TRACKED_DIRS = (*WRITE_DIRS, "_meta", "_archive")
MAX_CONTENT_CHARS = 4000
SIMILARITY_THRESHOLD = 0.9

_SECRET_PATTERNS = [
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"\bgsk_[A-Za-z0-9]{20,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"(?i)\b(password|passwd|api[_-]?key|secret|access[_-]?token)\s*[:=]\s*\S{6,}"),
]
_STOPWORDS = {"the", "a", "an", "is", "are", "of", "to", "in", "on", "my", "me", "do", "did"}
_STOPWORDS |= {"what", "which", "who", "about", "and", "or", "for", "it", "i", "you", "was"}


class VaultError(ValueError):
    """A vault operation was refused or could not be carried out."""


@dataclass
class Note:
    path: Path  # absolute
    rel: str  # vault-relative, forward slashes
    meta: NoteMeta | None
    body: str

    @property
    def title(self) -> str:
        return self.meta.title if self.meta else self.path.stem

    @property
    def updated(self) -> datetime:
        if self.meta:
            return self.meta.updated
        return datetime.fromtimestamp(self.path.stat().st_mtime)

    def summary(self, snippet_chars: int = 200) -> dict[str, Any]:
        body = " ".join(self.body.split())
        return {
            "path": self.rel,
            "title": self.title,
            "type": self.meta.type if self.meta else None,
            "tags": self.meta.tags if self.meta else [],
            "updated": self.updated.isoformat(timespec="seconds"),
            "snippet": body[:snippet_chars],
        }


def contains_secret(text: str) -> bool:
    return any(pattern.search(text) for pattern in _SECRET_PATTERNS)


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 1 and t not in _STOPWORDS]


class Vault:
    def __init__(
        self,
        root: Path,
        *,
        auto_commit: bool = True,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self.root = Path(root).resolve()
        self.auto_commit = auto_commit
        self._now = now or datetime.now

    # ------------------------------------------------------------------ layout

    def ensure_layout(self) -> None:
        for folder in TYPE_DIRS.values():
            (self.root / "Memory" / folder).mkdir(parents=True, exist_ok=True)
        for folder in ("Daily", "Summaries", "_meta", "_archive"):
            (self.root / folder).mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------- path safety

    def resolve(self, rel: str, *, write: bool) -> Path:
        """Turn a caller-supplied path into a safe absolute path, or raise VaultError."""
        if not isinstance(rel, str) or not rel.strip():
            raise VaultError("Path is empty")
        cleaned = rel.strip().replace("\\", "/")
        pure = PurePosixPath(cleaned)
        if pure.is_absolute() or Path(cleaned).is_absolute() or re.match(r"^[A-Za-z]:", cleaned):
            raise VaultError(f"Absolute paths are not allowed: {rel}")
        if ".." in pure.parts:
            raise VaultError(f"'..' is not allowed in paths: {rel}")
        # resolve() follows symlinks, so a link that points outside the vault fails the next check
        target = (self.root / Path(*pure.parts)).resolve()
        if not target.is_relative_to(self.root):
            raise VaultError(f"Path escapes the vault: {rel}")
        parts = target.relative_to(self.root).parts
        if len(parts) < 2:
            raise VaultError(f"Path must be a note inside a vault folder: {rel}")
        if any(part.startswith(".") for part in parts):
            raise VaultError(f"Hidden folders and files are off limits: {rel}")
        if target.suffix.lower() != ".md":
            raise VaultError(f"Only .md notes can be accessed: {rel}")
        if write and parts[0] not in WRITE_DIRS:
            allowed = ", ".join(f"{d}/" for d in WRITE_DIRS)
            raise VaultError(f"Writes are only allowed under {allowed} (got: {rel})")
        return target

    def _rel(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()

    # ----------------------------------------------------------------- reading

    def _load(self, path: Path) -> Note:
        text = path.read_text(encoding="utf-8")
        try:
            meta, body = parse_note(text)
            return Note(path, self._rel(path), meta, body)
        except NoteFormatError:
            # Hand-written notes without (valid) frontmatter are still readable and searchable.
            _, body = split_frontmatter(text)
            return Note(path, self._rel(path), None, body.strip())

    def _iter_notes(self, folders: tuple[str, ...]) -> list[Note]:
        notes: list[Note] = []
        for folder in folders:
            base = self.root / folder
            if not base.is_dir():
                continue
            for path in sorted(base.rglob("*.md")):
                resolved = path.resolve()
                if not resolved.is_relative_to(self.root) or not resolved.is_file():
                    continue  # symlink pointing out of the vault
                notes.append(self._load(resolved))
        return notes

    def read_note(self, rel: str) -> str:
        path = self.resolve(rel, write=False)
        if not path.is_file():
            raise VaultError(f"Note not found: {rel}")
        return path.read_text(encoding="utf-8")

    def list_recent(self, n: int = 10) -> list[dict[str, Any]]:
        notes = sorted(self._iter_notes(("Memory",)), key=lambda note: note.updated, reverse=True)
        return [note.summary() for note in notes[: max(1, min(n, 50))]]

    def search_notes(
        self, query: str, type: str | None = None, limit: int = 5
    ) -> list[dict[str, Any]]:
        """Keyword search over title, filename, tags and body, with a recency boost.

        `type` narrows the search, but if nothing of that type matches, all types are
        searched: small models often guess the type wrong (asking for a "fact" when the
        note was saved as a "preference"), and a wrong guess must not hide the memory.
        """
        if type is not None and type not in TYPE_DIRS:
            raise VaultError(f"Unknown note type '{type}'. Use one of: {', '.join(TYPE_DIRS)}")
        results = self._search(query, type, limit)
        if not results and type is not None:
            results = self._search(query, None, limit)
        return results

    def _search(self, query: str, type: str | None, limit: int) -> list[dict[str, Any]]:
        terms = set(_tokens(query))
        if not terms:
            return []
        now = self._now()
        scored: list[tuple[float, Note]] = []
        for note in self._iter_notes(SEARCH_DIRS):
            if type is not None and (note.meta is None or note.meta.type != type):
                continue
            title_terms = set(_tokens(f"{note.title} {note.path.stem}"))
            tag_terms = set(_tokens(" ".join(note.meta.tags))) if note.meta else set()
            body_terms = set(_tokens(note.body))
            score = (
                3.0 * len(terms & title_terms)
                + 2.0 * len(terms & tag_terms)
                + 1.0 * len(terms & body_terms)
            )
            if score == 0:
                continue
            age_days = max((now - note.updated).total_seconds() / 86400, 0.0)
            score += 1.0 / (1.0 + age_days / 30.0)  # newer notes win ties
            scored.append((score, note))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        results = []
        for score, note in scored[: max(1, min(limit, 20))]:
            results.append({**note.summary(), "score": round(score, 2)})
        return results

    # ----------------------------------------------------------------- writing

    def _check_content(self, content: str) -> str:
        cleaned = content.strip()
        if not cleaned:
            raise VaultError("Content is empty")
        if len(cleaned) > MAX_CONTENT_CHARS:
            raise VaultError(
                f"Content is too long ({len(cleaned)} chars, max {MAX_CONTENT_CHARS}). "
                "Store a short summary and a source pointer instead."
            )
        if contains_secret(cleaned):
            raise VaultError("Content looks like it contains a secret or token; not stored.")
        return cleaned

    def _find_similar(self, note_type: str, content: str) -> Note | None:
        folder = self.root / "Memory" / TYPE_DIRS[note_type]
        if not folder.is_dir():
            return None
        target = " ".join(content.lower().split())
        for path in sorted(folder.glob("*.md")):
            note = self._load(path)
            existing = " ".join(note.body.lower().split())
            if SequenceMatcher(None, existing, target).ratio() >= SIMILARITY_THRESHOLD:
                return note
        return None

    def write_memory(
        self,
        title: str,
        content: str,
        type: str = "fact",
        tags: list[str] | None = None,
        source: str = "thread:main",
        sensitive: bool = False,
    ) -> dict[str, Any]:
        """Create a memory note, or update the existing one with the same title or content."""
        if type not in TYPE_DIRS:
            raise VaultError(f"Unknown note type '{type}'. Use one of: {', '.join(TYPE_DIRS)}")
        if not title or not title.strip():
            raise VaultError("Title is empty")
        if contains_secret(title):
            raise VaultError("Title looks like it contains a secret or token; not stored.")
        body = self._check_content(content)
        self.ensure_layout()
        now = self._now().replace(microsecond=0)
        slug = slugify(title)
        rel = f"Memory/{TYPE_DIRS[type]}/{slug}.md"
        path = self.resolve(rel, write=True)

        existing: Note | None = self._load(path) if path.is_file() else None
        if existing is not None and existing.meta is None:
            # A hand-written note already lives here. Never overwrite it silently.
            raise VaultError(
                f"{rel} exists but has no Harness frontmatter. "
                "Use update_note to change it, or pick a different title."
            )
        if existing is None:
            similar = self._find_similar(type, body)
            existing = similar if similar is not None and similar.meta is not None else None

        if existing is not None and existing.meta is not None:
            merged_tags = list(dict.fromkeys([*existing.meta.tags, *(tags or [])]))
            meta = NoteMeta.model_validate(
                {
                    **existing.meta.model_dump(),
                    "updated": now,
                    "source": source,
                    "sensitive": sensitive or existing.meta.sensitive,
                    "tags": merged_tags,
                }
            )
            path, action = existing.path, "updated"
        else:
            meta = NoteMeta(
                id=f"{now.date().isoformat()}-{slug}",
                title=title.strip(),
                type=type,  # type: ignore[arg-type]
                created=now,
                updated=now,
                source=source,
                sensitive=sensitive,
                tags=tags or [],
            )
            action = "created"

        path.write_text(serialize_note(meta, body), encoding="utf-8")
        self.rebuild_index()
        self.commit(f"memory: {action} {self._rel(path)}")
        return {"action": action, "path": self._rel(path), "id": meta.id}

    def update_note(self, rel: str, content: str) -> dict[str, Any]:
        """Replace the body of an existing note; frontmatter is kept and `updated` is bumped."""
        path = self.resolve(rel, write=True)
        if not path.is_file():
            raise VaultError(f"Note not found: {rel}")
        body = self._check_content(content)
        note = self._load(path)
        if note.meta is not None:
            meta = note.meta.model_copy(update={"updated": self._now().replace(microsecond=0)})
            path.write_text(serialize_note(meta, body), encoding="utf-8")
        else:
            path.write_text(body + "\n", encoding="utf-8")
        self.rebuild_index()
        self.commit(f"memory: updated {self._rel(path)}")
        return {"action": "updated", "path": self._rel(path)}

    def append_daily(self, content: str) -> dict[str, Any]:
        """Append one timestamped line to today's daily note."""
        line = " ".join(self._check_content(content).split())
        self.ensure_layout()
        now = self._now()
        rel = f"Daily/{now.date().isoformat()}.md"
        path = self.resolve(rel, write=True)
        if not path.is_file():
            path.write_text(f"# {now.date().isoformat()}\n\n", encoding="utf-8")
        with path.open("a", encoding="utf-8") as handle:
            handle.write(f"- {now.strftime('%H:%M')} {line}\n")
        self.commit(f"daily: {rel}")
        return {"action": "appended", "path": rel}

    def archive_note(self, rel: str) -> dict[str, Any]:
        """Move a note to _archive/. Notes are never deleted."""
        path = self.resolve(rel, write=True)
        if not path.is_file():
            raise VaultError(f"Note not found: {rel}")
        destination = self.root / "_archive" / path.relative_to(self.root)
        if destination.exists():
            stamp = self._now().strftime("%Y%m%d-%H%M%S")
            destination = destination.with_name(f"{destination.stem}-{stamp}.md")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(destination))
        self.rebuild_index()
        self.commit(f"memory: archived {self._rel(path)}")
        return {"action": "archived", "from": self._rel(path), "to": self._rel(destination)}

    # ------------------------------------------------------------------- index

    def rebuild_index(self) -> Path:
        """Regenerate _meta/index.md: a table of contents of Memory/ grouped by type."""
        notes = self._iter_notes(("Memory",))
        lines = ["# Memory index", "", "_Generated by Harness. Do not edit; it is rebuilt._", ""]
        for note_type, folder in TYPE_DIRS.items():
            group = [n for n in notes if n.path.parent.name == folder]
            lines.append(f"## {folder} ({len(group)})")
            for note in sorted(group, key=lambda n: n.title.lower()):
                date = note.updated.date().isoformat()
                lines.append(f"- [[{note.path.stem}|{note.title}]] ({note_type}, updated {date})")
            lines.append("")
        index = self.root / "_meta" / "index.md"
        index.parent.mkdir(parents=True, exist_ok=True)
        index.write_text("\n".join(lines), encoding="utf-8")
        return index

    # --------------------------------------------------------------------- git

    def _git(self, *args: str, config: tuple[str, ...] = ()) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-C", str(self.root), *config, *args],
            # Inside the MCP server, stdin is the protocol pipe. git must never inherit it,
            # or it blocks waiting on input that belongs to the MCP client.
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

    def _ensure_repo(self) -> None:
        # The vault must be its OWN repository. If it merely sits inside another repo
        # (for example ./vault inside the project checkout), give it one.
        top = self._git("rev-parse", "--show-toplevel")
        if top.returncode == 0 and Path(top.stdout.strip()).resolve() == self.root:
            return
        self._git("init", "-q")

    def commit(self, message: str) -> bool:
        """Commit vault changes. Returns True if a commit was made. Never raises."""
        if not self.auto_commit or shutil.which("git") is None:
            return False
        try:
            self._ensure_repo()
            tracked = [d for d in TRACKED_DIRS if (self.root / d).exists()]
            if not tracked:
                return False
            # Only the folders Harness manages: never sweeps in .obsidian or unrelated notes.
            self._git("add", "-A", "--", *tracked)
            if self._git("diff", "--cached", "--quiet").returncode == 0:
                return False
            identity: tuple[str, ...] = ()
            if not self._git("config", "user.name").stdout.strip():
                identity = ("-c", "user.name=Harness", "-c", "user.email=harness@localhost")
            result = self._git("commit", "-q", "-m", message, config=identity)
            if result.returncode != 0:
                log.warning("vault commit failed: %s", result.stderr.strip())
                return False
            return True
        except (OSError, subprocess.SubprocessError) as exc:
            log.warning("vault commit failed: %s", exc)
            return False
