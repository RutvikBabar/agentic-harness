from __future__ import annotations

import os
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from harness.memory.schema import parse_note
from harness.memory.vault import Vault, VaultError, contains_secret


class Clock:
    """A settable clock so tests control `created` / `updated` and recency."""

    def __init__(self) -> None:
        self.now = datetime(2026, 12, 7, 10, 0, 0)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kwargs: float) -> None:
        self.now += timedelta(**kwargs)


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def vault(tmp_path: Path, clock: Clock) -> Vault:
    v = Vault(tmp_path / "vault", auto_commit=False, now=clock)
    v.ensure_layout()
    return v


def _git(root: Path, *args: str) -> str:
    result = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
    return result.stdout.strip()


# ------------------------------------------------------------------ path safety


@pytest.mark.parametrize(
    "bad",
    [
        "../outside.md",
        "Memory/../../outside.md",
        "Memory/Facts/../../../outside.md",
        "..\\outside.md",
        "/etc/passwd.md",
        "C:/Windows/system.md",
        "C:\\Windows\\system.md",
        "",
        "   ",
    ],
)
def test_escaping_paths_are_refused_for_read_and_write(vault: Vault, bad: str) -> None:
    for write in (True, False):
        with pytest.raises(VaultError):
            vault.resolve(bad, write=write)


@pytest.mark.parametrize(
    "bad",
    ["_meta/index.md", "_archive/x.md", "Other/x.md", "note.md", ".obsidian/app.md", ".git/x.md"],
)
def test_writes_outside_memory_daily_summaries_are_refused(vault: Vault, bad: str) -> None:
    with pytest.raises(VaultError):
        vault.resolve(bad, write=True)


def test_hidden_folders_cannot_even_be_read(vault: Vault) -> None:
    with pytest.raises(VaultError, match="Hidden"):
        vault.resolve(".git/config.md", write=False)
    with pytest.raises(VaultError, match="Hidden"):
        vault.resolve("Memory/.secret/x.md", write=False)


def test_only_markdown_is_accessible(vault: Vault) -> None:
    with pytest.raises(VaultError, match=r"\.md"):
        vault.resolve("Memory/Facts/script.py", write=True)


def test_valid_paths_resolve_inside_the_vault(vault: Vault) -> None:
    for rel in ("Memory/Facts/a.md", "Daily/2026-12-07.md", "Summaries/s.md"):
        assert vault.resolve(rel, write=True).is_relative_to(vault.root)
    # Reading the generated index is fine; writing it by path is not.
    assert vault.resolve("_meta/index.md", write=False).name == "index.md"


def test_symlink_escape_is_refused(vault: Vault, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.md").write_text("top secret", encoding="utf-8")
    link = vault.root / "Memory" / "Facts" / "link"
    try:
        os.symlink(outside, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("creating symlinks is not permitted on this machine")

    with pytest.raises(VaultError, match="escapes"):
        vault.resolve("Memory/Facts/link/secret.md", write=False)
    with pytest.raises(VaultError, match="escapes"):
        vault.update_note("Memory/Facts/link/secret.md", "overwritten")
    assert (outside / "secret.md").read_text(encoding="utf-8") == "top secret"
    # ...and the linked file must not leak through search either
    assert vault.search_notes("secret") == []


def test_update_and_archive_refuse_escaping_paths(vault: Vault, tmp_path: Path) -> None:
    victim = tmp_path / "victim.md"
    victim.write_text("keep me", encoding="utf-8")
    for call in (
        lambda: vault.update_note("../victim.md", "x"),
        lambda: vault.archive_note("../victim.md"),
        lambda: vault.read_note("../victim.md"),
    ):
        with pytest.raises(VaultError):
            call()
    assert victim.read_text(encoding="utf-8") == "keep me"


# --------------------------------------------------------------------- writing


def test_write_memory_creates_a_note_with_frontmatter(vault: Vault) -> None:
    result = vault.write_memory(
        "Prefers concise answers", "User prefers concise answers.", "preference", ["Style"]
    )

    assert result == {
        "action": "created",
        "path": "Memory/Preferences/prefers-concise-answers.md",
        "id": "2026-12-07-prefers-concise-answers",
    }
    meta, body = parse_note(vault.read_note(result["path"]))
    assert (meta.type, meta.tags, meta.sensitive) == ("preference", ["style"], False)
    assert meta.created == meta.updated == datetime(2026, 12, 7, 10, 0, 0)
    assert body == "User prefers concise answers."


@pytest.mark.parametrize(
    ("note_type", "folder"),
    [
        ("fact", "Facts"),
        ("preference", "Preferences"),
        ("decision", "Decisions"),
        ("project", "Projects"),
        ("person", "People"),
    ],
)
def test_each_type_goes_to_its_folder(vault: Vault, note_type: str, folder: str) -> None:
    result = vault.write_memory("A title", "Some content.", note_type)
    assert result["path"] == f"Memory/{folder}/a-title.md"


def test_a_hostile_title_cannot_escape_the_type_folder(vault: Vault) -> None:
    result = vault.write_memory("../../../etc/passwd", "harmless", "fact")
    assert result["path"] == "Memory/Facts/etc-passwd.md"


def test_same_title_updates_instead_of_duplicating(vault: Vault, clock: Clock) -> None:
    first = vault.write_memory("Favourite colour", "Blue.", "fact", ["colour"])
    clock.advance(days=2)
    second = vault.write_memory("Favourite colour", "Green, changed from blue.", "fact", ["taste"])

    assert second["action"] == "updated"
    assert second["path"] == first["path"]
    assert len(list((vault.root / "Memory" / "Facts").glob("*.md"))) == 1
    meta, body = parse_note(vault.read_note(first["path"]))
    assert body == "Green, changed from blue."
    assert meta.created == datetime(2026, 12, 7, 10, 0, 0)
    assert meta.updated == datetime(2026, 12, 9, 10, 0, 0)
    assert meta.tags == ["colour", "taste"]


def test_near_identical_content_updates_the_existing_note(vault: Vault) -> None:
    vault.write_memory("Coffee order", "User drinks a flat white with oat milk.", "preference")
    result = vault.write_memory(
        "Usual coffee", "User drinks a flat white with oat milk", "preference"
    )

    assert result["action"] == "updated"
    assert result["path"] == "Memory/Preferences/coffee-order.md"


def test_different_content_creates_a_second_note(vault: Vault) -> None:
    vault.write_memory("Coffee order", "User drinks a flat white.", "preference")
    result = vault.write_memory("Editor", "User writes code in Neovim.", "preference")

    assert result["action"] == "created"
    assert len(list((vault.root / "Memory" / "Preferences").glob("*.md"))) == 2


def test_hand_written_note_is_never_overwritten(vault: Vault) -> None:
    path = vault.root / "Memory" / "Facts" / "my-note.md"
    path.write_text("Written by hand in Obsidian.\n", encoding="utf-8")

    with pytest.raises(VaultError, match="no Harness frontmatter"):
        vault.write_memory("My note", "Machine content.", "fact")
    assert path.read_text(encoding="utf-8") == "Written by hand in Obsidian.\n"


# Fake credentials, assembled at runtime so no token-shaped literal sits in the repository
# (a public repo's secret scanner would flag one, even though these are made up).
FAKE_SECRETS = [
    "my key is " + "sk-" + "a1b2c3d4" * 4,
    "token " + "ghp_" + "a1B2c3D4" * 5,
    "AKIA" + "ABCDEFGH12345678" + " is the access key",
    "-----BEGIN RSA " + "PRIVATE KEY-----",
    "password: " + "hunter2hunter2",
    "API_KEY=" + "abcdef123456",
]


@pytest.mark.parametrize("secret", FAKE_SECRETS, ids=["sk", "ghp", "aws", "pem", "password", "kv"])
def test_secrets_are_not_stored(vault: Vault, secret: str) -> None:
    assert contains_secret(secret)
    with pytest.raises(VaultError, match="secret"):
        vault.write_memory("A note", secret, "fact")
    with pytest.raises(VaultError, match="secret"):
        vault.append_daily(secret)
    assert list((vault.root / "Memory").rglob("*.md")) == []


def test_ordinary_text_is_not_mistaken_for_a_secret() -> None:
    for text in ("The token limit is 800 tokens.", "Decided to skip the password manager demo."):
        assert not contains_secret(text)


def test_bad_input_is_refused(vault: Vault) -> None:
    with pytest.raises(VaultError, match="Unknown note type"):
        vault.write_memory("T", "c", "banana")
    with pytest.raises(VaultError, match="empty"):
        vault.write_memory("T", "   ", "fact")
    with pytest.raises(VaultError, match="empty"):
        vault.write_memory("  ", "content", "fact")
    with pytest.raises(VaultError, match="too long"):
        vault.write_memory("T", "x" * 5000, "fact")


def test_update_note_keeps_frontmatter_and_bumps_updated(vault: Vault, clock: Clock) -> None:
    path = vault.write_memory("Editor", "Uses Vim.", "preference")["path"]
    clock.advance(hours=3)
    vault.update_note(path, "Uses Neovim.")

    meta, body = parse_note(vault.read_note(path))
    assert body == "Uses Neovim."
    assert meta.id == "2026-12-07-editor"
    assert meta.created == datetime(2026, 12, 7, 10, 0, 0)
    assert meta.updated == datetime(2026, 12, 7, 13, 0, 0)


def test_update_note_requires_an_existing_note(vault: Vault) -> None:
    with pytest.raises(VaultError, match="not found"):
        vault.update_note("Memory/Facts/missing.md", "x")


def test_append_daily_adds_timestamped_lines(vault: Vault, clock: Clock) -> None:
    vault.append_daily("Started Phase 2.")
    clock.advance(minutes=75)
    result = vault.append_daily("Finished\nthe vault code.")

    assert result["path"] == "Daily/2026-12-07.md"
    text = vault.read_note("Daily/2026-12-07.md")
    assert text == "# 2026-12-07\n\n- 10:00 Started Phase 2.\n- 11:15 Finished the vault code.\n"


# --------------------------------------------------------------- search / recent


def test_search_ranks_title_over_tag_over_body(vault: Vault) -> None:
    vault.write_memory("Notes on gardening", "Unrelated text about plants.", "fact")
    vault.write_memory("Weekend plans", "Something else entirely.", "fact", ["gardening"])
    vault.write_memory("Random", "Mentions gardening once in the body.", "fact")
    vault.write_memory("Cooking", "Nothing relevant here.", "fact")

    titles = [hit["title"] for hit in vault.search_notes("gardening")]

    assert titles == ["Notes on gardening", "Weekend plans", "Random"]


def test_search_filters_by_type_and_respects_limit(vault: Vault) -> None:
    vault.write_memory("Tea fact", "Tea comes from Camellia sinensis.", "fact")
    vault.write_memory("Tea preference", "User likes green tea.", "preference")

    assert [h["type"] for h in vault.search_notes("tea", type="preference")] == ["preference"]
    assert [h["type"] for h in vault.search_notes("tea", type="fact")] == ["fact"]
    assert len(vault.search_notes("tea", limit=1)) == 1
    with pytest.raises(VaultError, match="Unknown note type"):
        vault.search_notes("tea", type="banana")


def test_wrong_type_guess_falls_back_to_all_types(vault: Vault) -> None:
    """Seen live: llama3.1 searched type="fact" for a note saved as a preference."""
    vault.write_memory("Favourite programming language", "User likes Rust.", "preference")

    hits = vault.search_notes("favourite programming language", type="fact", limit=1)

    assert [h["type"] for h in hits] == ["preference"]
    assert vault.search_notes("nonexistentword", type="fact") == []


def test_search_prefers_the_newer_note_on_a_tie(vault: Vault, clock: Clock) -> None:
    vault.write_memory("Office location one", "The office is in Pune.", "fact")
    clock.advance(days=200)
    vault.write_memory("Office location two", "The office moved to Mumbai, far away.", "fact")

    assert vault.search_notes("office location")[0]["title"] == "Office location two"


def test_search_finds_hand_written_notes_and_ignores_stopword_only_queries(vault: Vault) -> None:
    (vault.root / "Memory" / "Facts" / "cricket.md").write_text(
        "I play cricket on Sundays.\n", encoding="utf-8"
    )

    assert [h["path"] for h in vault.search_notes("cricket")] == ["Memory/Facts/cricket.md"]
    assert vault.search_notes("what is the") == []
    assert vault.search_notes("nonexistentword") == []


def test_list_recent_is_newest_first(vault: Vault, clock: Clock) -> None:
    for title in ("First", "Second", "Third"):
        vault.write_memory(title, f"Content of {title}, quite distinct {title * 3}.", "fact")
        clock.advance(hours=1)

    assert [n["title"] for n in vault.list_recent(2)] == ["Third", "Second"]


# ------------------------------------------------------------ archive and index


def test_archive_moves_the_note_and_keeps_its_content(vault: Vault) -> None:
    path = vault.write_memory("Old idea", "We will use Redis.", "decision")["path"]
    result = vault.archive_note(path)

    assert result["to"] == "_archive/Memory/Decisions/old-idea.md"
    assert not (vault.root / path).exists()
    assert "We will use Redis." in (vault.root / result["to"]).read_text(encoding="utf-8")
    assert vault.search_notes("redis") == []


def test_archiving_the_same_name_twice_keeps_both_copies(vault: Vault, clock: Clock) -> None:
    for content in ("First version of the idea.", "A completely different second idea!"):
        path = vault.write_memory("Idea", content, "decision")["path"]
        vault.archive_note(path)
        clock.advance(minutes=5)

    archived = list((vault.root / "_archive" / "Memory" / "Decisions").glob("*.md"))
    assert len(archived) == 2


def test_index_lists_notes_by_type_and_is_rebuilt(vault: Vault) -> None:
    vault.write_memory("Favourite colour", "Blue.", "fact")
    path = vault.write_memory("Use SQLite", "Chosen for checkpoints.", "decision")["path"]
    index = (vault.root / "_meta" / "index.md").read_text(encoding="utf-8")

    assert "## Facts (1)" in index
    assert "## Decisions (1)" in index
    assert "[[use-sqlite|Use SQLite]]" in index

    vault.archive_note(path)
    index = (vault.root / "_meta" / "index.md").read_text(encoding="utf-8")
    assert "## Decisions (0)" in index
    assert "use-sqlite" not in index


# ---------------------------------------------------------------------- git


@pytest.fixture
def git_vault(tmp_path: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch) -> Vault:
    for key, value in {
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }.items():
        monkeypatch.setenv(key, value)
    v = Vault(tmp_path / "vault", auto_commit=True, now=clock)
    v.ensure_layout()
    return v


def test_every_write_is_committed(git_vault: Vault) -> None:
    path = git_vault.write_memory("Favourite colour", "Blue.", "fact")["path"]
    git_vault.update_note(path, "Green.")
    git_vault.append_daily("Changed colour.")
    git_vault.archive_note(path)

    log = _git(git_vault.root, "log", "--pretty=%s").splitlines()
    assert log == [
        "memory: archived Memory/Facts/favourite-colour.md",
        "daily: Daily/2026-12-07.md",
        "memory: updated Memory/Facts/favourite-colour.md",
        "memory: created Memory/Facts/favourite-colour.md",
    ]
    assert _git(git_vault.root, "status", "--porcelain") == ""


def test_a_change_can_be_undone_from_git_history(git_vault: Vault) -> None:
    path = git_vault.write_memory("Favourite colour", "Blue.", "fact")["path"]
    git_vault.update_note(path, "Green.")

    previous = _git(git_vault.root, "show", f"HEAD~1:{path}")
    assert "Blue." in previous


def test_vault_inside_another_repo_gets_its_own_repo(
    tmp_path: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """./vault lives inside the project checkout. Its commits must not land in that repo."""
    for key in ("GIT_AUTHOR_NAME", "GIT_COMMITTER_NAME"):
        monkeypatch.setenv(key, "Test")
    for key in ("GIT_AUTHOR_EMAIL", "GIT_COMMITTER_EMAIL"):
        monkeypatch.setenv(key, "test@example.com")
    project = tmp_path / "project"
    project.mkdir()
    subprocess.run(["git", "-C", str(project), "init", "-q"], check=True)
    (project / ".gitignore").write_text("vault/\n", encoding="utf-8")

    vault = Vault(project / "vault", auto_commit=True, now=clock)
    vault.write_memory("Fact", "Some fact.", "fact")

    assert (vault.root / ".git").exists()
    assert Path(_git(vault.root, "rev-parse", "--show-toplevel")).resolve() == vault.root
    assert _git(vault.root, "log", "--pretty=%s") == "memory: created Memory/Facts/fact.md"
    # the outer project repo has no commits and nothing staged
    assert _git(project, "status", "--porcelain").splitlines() == ["?? .gitignore"]


def test_commit_only_touches_harness_folders(git_vault: Vault) -> None:
    (git_vault.root / ".obsidian").mkdir()
    (git_vault.root / ".obsidian" / "app.json").write_text("{}", encoding="utf-8")
    (git_vault.root / "Personal diary.md").write_text("private", encoding="utf-8")

    git_vault.write_memory("Fact", "Some fact.", "fact")

    tracked = _git(git_vault.root, "ls-files").splitlines()
    assert "Memory/Facts/fact.md" in tracked
    assert "_meta/index.md" in tracked
    assert not any(name.startswith(".obsidian") or "diary" in name for name in tracked)
