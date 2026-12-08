from __future__ import annotations

from datetime import datetime

import pytest

from harness.memory.schema import (
    NoteFormatError,
    NoteMeta,
    parse_note,
    serialize_note,
    slugify,
    split_frontmatter,
)


def _meta(**overrides: object) -> NoteMeta:
    base: dict[str, object] = {
        "id": "2026-12-07-prefers-concise-answers",
        "title": "Prefers concise answers",
        "type": "preference",
        "created": datetime(2026, 12, 7, 23, 41),
        "updated": datetime(2026, 12, 7, 23, 41),
        "source": "thread:main",
        "confidence": 0.8,
        "sensitive": False,
        "tags": ["style"],
    }
    return NoteMeta.model_validate({**base, **overrides})


def test_round_trip_keeps_every_field() -> None:
    meta = _meta(supersedes="2026-11-01-old-note")
    body = "User prefers concise answers with complete code.\n\nRelated: [[Project Harness]]"

    parsed_meta, parsed_body = parse_note(serialize_note(meta, body))

    assert parsed_meta == meta
    assert parsed_body == body


def test_serialized_note_is_obsidian_frontmatter() -> None:
    text = serialize_note(_meta(), "Body.")

    assert text.startswith("---\nid: 2026-12-07-prefers-concise-answers\n")
    assert "\n---\nBody.\n" in text
    assert "supersedes" not in text  # unset optional fields are left out


def test_round_trip_survives_unicode_and_colons() -> None:
    meta = _meta(title="Café: opening hours — é")
    parsed_meta, parsed_body = parse_note(serialize_note(meta, "Opens at 9:00. Naïve test."))

    assert parsed_meta.title == "Café: opening hours — é"
    assert parsed_body == "Opens at 9:00. Naïve test."


def test_tags_are_normalised() -> None:
    assert _meta(tags=["#Style", " style ", "Work"]).tags == ["style", "work"]
    assert _meta(tags="a, b").tags == ["a", "b"]
    assert _meta(tags=None).tags == []


def test_note_without_frontmatter_is_rejected_by_parse_but_split_is_lenient() -> None:
    with pytest.raises(NoteFormatError):
        parse_note("just some text")
    assert split_frontmatter("just some text") == (None, "just some text")


def test_invalid_frontmatter_values_are_rejected() -> None:
    bad_type = serialize_note(_meta(), "x").replace("type: preference", "type: banana")
    with pytest.raises(NoteFormatError):
        parse_note(bad_type)
    with pytest.raises(ValueError):
        _meta(confidence=1.5)


def test_windows_line_endings_parse() -> None:
    text = serialize_note(_meta(), "Body.").replace("\n", "\r\n")
    meta, body = parse_note(text)
    assert meta.title == "Prefers concise answers"
    assert body == "Body."


@pytest.mark.parametrize(
    ("title", "slug"),
    [
        ("Prefers concise answers", "prefers-concise-answers"),
        ("  Weird!! / Title: v2  ", "weird-title-v2"),
        ("../../etc/passwd", "etc-passwd"),
        ("???", "note"),
    ],
)
def test_slugify(title: str, slug: str) -> None:
    assert slugify(title) == slug


def test_slugify_caps_length() -> None:
    assert len(slugify("word " * 50)) <= 60
