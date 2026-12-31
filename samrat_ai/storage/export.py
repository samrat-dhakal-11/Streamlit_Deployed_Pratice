"""Markdown transcript exporter for Samrat AI (no Streamlit imports)."""

from __future__ import annotations

import re

from samrat_ai.storage.repository import Conversation


def conversation_to_markdown(
    conversation: Conversation,
    app_name: str = "Samrat AI",
) -> str:
    """Render a conversation as a clean Markdown transcript.

    System prompts and internal rolling summaries are intentionally excluded.
    """
    header_lines = [
        f"# {app_name} — {conversation.title}",
        "",
        f"*Created: {conversation.created_at}*",
    ]
    body_blocks: list[str] = ["\n".join(header_lines)]

    speakers = {"user": "You", "assistant": app_name}
    for msg in conversation.messages:
        role = msg.get("role")
        content = msg.get("content", "")
        if role not in speakers:
            continue
        body_blocks.append(f"## {speakers[role]}\n\n{content}")

    return "\n\n".join(body_blocks) + "\n"


def export_filename(conversation: Conversation) -> str:
    """Build a safe download filename for a Markdown transcript."""
    slug = re.sub(r"[^a-z0-9]+", "-", conversation.title.lower()).strip("-")
    slug = slug[:40] or "chat"
    return f"samrat-ai-{slug}.md"
