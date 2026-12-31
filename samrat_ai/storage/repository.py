"""Conversation repository with atomic JSON persistence (no Streamlit imports)."""

from __future__ import annotations

import json
import logging
import os
import tempfile
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

Message = dict[str, str]
DEFAULT_TITLE = "New chat"


@dataclass
class Conversation:
    """A single chat thread with metadata and rolling summary state."""

    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    title: str = DEFAULT_TITLE
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    messages: list[Message] = field(default_factory=list)
    summary: str = ""
    summarized_count: int = 0
    ended: bool = False


def new_conversation() -> Conversation:
    """Create an empty conversation with a unique ID and UTC timestamp."""
    return Conversation()


def make_title(first_message: str, max_length: int = 44) -> str:
    """Derive a concise single-line title from the first user message."""
    cleaned = " ".join(first_message.replace("\x00", "").split())
    if not cleaned:
        return DEFAULT_TITLE
    if len(cleaned) <= max_length:
        return cleaned
    return cleaned[: max_length - 1].rstrip() + "…"


def ensure_title(conversation: Conversation) -> None:
    """Populate the title from the first user message if it is still default."""
    if conversation.title != DEFAULT_TITLE:
        return
    for msg in conversation.messages:
        if msg.get("role") == "user" and msg.get("content", "").strip():
            conversation.title = make_title(msg["content"])
            return


def _clean_messages(raw: object) -> list[Message]:
    """Keep only well-formed user and assistant messages."""
    if not isinstance(raw, list):
        return []
    cleaned: list[Message] = []
    for item in raw:
        if (
            isinstance(item, dict)
            and item.get("role") in ("user", "assistant")
            and isinstance(item.get("content"), str)
        ):
            cleaned.append({"role": item["role"], "content": item["content"]})
    return cleaned


def _parse_conversation(item: object) -> Conversation | None:
    """Parse one serialized conversation dict, returning None if malformed."""
    if not isinstance(item, dict):
        return None
    messages = _clean_messages(item.get("messages", []))
    raw_id = item.get("id")
    conv_id = str(raw_id).strip() if isinstance(raw_id, str) and raw_id.strip() else uuid.uuid4().hex[:12]
    raw_title = item.get("title")
    title = str(raw_title).strip() if isinstance(raw_title, str) and raw_title.strip() else DEFAULT_TITLE
    raw_created = item.get("created_at")
    created_at = (
        str(raw_created).strip()
        if isinstance(raw_created, str) and raw_created.strip()
        else datetime.now(timezone.utc).isoformat()
    )
    try:
        raw_count = int(item.get("summarized_count", 0))
    except (TypeError, ValueError):
        raw_count = 0
    summarized_count = min(max(raw_count, 0), len(messages))
    summary = str(item.get("summary", "")) if item.get("summary") is not None else ""

    conv = Conversation(
        id=conv_id,
        title=title,
        created_at=created_at,
        messages=messages,
        summary=summary,
        summarized_count=summarized_count,
        ended=bool(item.get("ended", False)),
    )
    ensure_title(conv)
    return conv


def load_conversations(path: Path) -> list[Conversation]:
    """Load saved conversations from JSON; return [] if missing or corrupt."""
    if not path.exists():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as err:
        logger.warning("Could not load conversations file (%s)", type(err).__name__)
        return []

    if not isinstance(raw, list):
        logger.warning("Conversations file has unexpected top-level type")
        return []

    result: list[Conversation] = []
    for entry in raw:
        parsed = _parse_conversation(entry)
        if parsed is not None:
            result.append(parsed)
    return result


def save_conversations(conversations: list[Conversation], path: Path) -> None:
    """Persist conversations atomically using a temp file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(conv) for conv in conversations]
    fd, temp_name = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".json")
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def upsert_conversation(
    conversations: list[Conversation], conversation: Conversation
) -> list[Conversation]:
    """Insert or update a conversation and keep the list newest-first."""
    remaining = [item for item in conversations if item.id != conversation.id]
    return [conversation, *remaining]


def delete_conversation(
    conversations: list[Conversation], conversation_id: str
) -> list[Conversation]:
    """Remove a conversation by ID, returning a new list."""
    return [item for item in conversations if item.id != conversation_id]


def search_conversations(
    conversations: list[Conversation], query: str
) -> list[Conversation]:
    """Filter conversations whose title or messages contain the query text."""
    needle = query.strip().lower()
    if not needle:
        return list(conversations)
    matches: list[Conversation] = []
    for conv in conversations:
        if needle in conv.title.lower():
            matches.append(conv)
            continue
        if any(needle in msg["content"].lower() for msg in conv.messages):
            matches.append(conv)
    return matches
