"""Unit tests for conversation repository and atomic persistence."""

from __future__ import annotations

import json
from pathlib import Path

from samrat_ai.storage.repository import (
    Conversation,
    delete_conversation,
    ensure_title,
    load_conversations,
    make_title,
    new_conversation,
    save_conversations,
    search_conversations,
    upsert_conversation,
)


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    """Saved conversations load back with identical metadata and messages."""
    path = tmp_path / "conversations.json"
    conv = Conversation(
        id="abc123",
        title="Python tips",
        created_at="2026-12-31T10:00:00+00:00",
        messages=[
            {"role": "user", "content": "Explain list comprehensions"},
            {"role": "assistant", "content": "They build lists concisely."},
        ],
        summary="Discussed Python syntax.",
        summarized_count=1,
        ended=False,
    )

    save_conversations([conv], path)
    loaded = load_conversations(path)

    assert len(loaded) == 1
    assert loaded[0] == conv
    assert list(tmp_path.glob(".tmp-*")) == []


def test_load_missing_file_returns_empty(tmp_path: Path) -> None:
    """A missing JSON file returns an empty list without raising."""
    assert load_conversations(tmp_path / "missing.json") == []


def test_load_corrupt_json_returns_empty(tmp_path: Path) -> None:
    """Corrupt JSON does not crash the application."""
    path = tmp_path / "conversations.json"
    path.write_text("{not valid json", encoding="utf-8")

    assert load_conversations(path) == []


def test_load_unexpected_top_level_returns_empty(tmp_path: Path) -> None:
    """A JSON object where a list is expected returns an empty list."""
    path = tmp_path / "conversations.json"
    path.write_text(json.dumps({"wrong": "shape"}), encoding="utf-8")

    assert load_conversations(path) == []


def test_load_skips_malformed_messages_and_entries(tmp_path: Path) -> None:
    """Malformed entries are ignored while valid conversations still load."""
    path = tmp_path / "conversations.json"
    payload = [
        "bad-entry",
        {
            "id": "valid1",
            "title": "",
            "created_at": "2026-12-31T10:00:00+00:00",
            "messages": [
                {"role": "system", "content": "Hidden"},
                {"role": "user", "content": "Hello Samrat AI"},
                {"role": "assistant", "content": 123},
                {"role": "assistant", "content": "Hi there!"},
            ],
            "summarized_count": 99,
        },
    ]
    path.write_text(json.dumps(payload), encoding="utf-8")

    loaded = load_conversations(path)
    assert len(loaded) == 1
    assert loaded[0].id == "valid1"
    assert loaded[0].title == "Hello Samrat AI"
    assert loaded[0].messages == [
        {"role": "user", "content": "Hello Samrat AI"},
        {"role": "assistant", "content": "Hi there!"},
    ]
    assert loaded[0].summarized_count == 2


def test_make_title_and_ensure_title() -> None:
    """Titles come from the first user message and truncate cleanly."""
    assert make_title("   First   line\nsecond line  ") == "First line second line"
    long_title = make_title("a" * 60, max_length=20)
    assert len(long_title) == 20
    assert long_title.endswith("…")

    conv = new_conversation()
    conv.messages.append({"role": "user", "content": "Plan my week"})
    ensure_title(conv)
    assert conv.title == "Plan my week"


def test_upsert_delete_and_search() -> None:
    """Upsert orders newest-first; delete removes by ID; search checks title & body."""
    c1 = Conversation(
        id="1",
        title="Study plan",
        messages=[{"role": "user", "content": "Help me learn Python"}],
    )
    c2 = Conversation(
        id="2",
        title="Email draft",
        messages=[{"role": "user", "content": "Reschedule Friday call"}],
    )

    items = upsert_conversation([c1], c2)
    assert [c.id for c in items] == ["2", "1"]

    assert [c.id for c in search_conversations(items, "python")] == ["1"]
    assert [c.id for c in search_conversations(items, "EMAIL")] == ["2"]
    assert [c.id for c in search_conversations(items, "")] == ["2", "1"]

    remaining = delete_conversation(items, "2")
    assert [c.id for c in remaining] == ["1"]
