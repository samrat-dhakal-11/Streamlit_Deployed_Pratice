"""Prompt templates for Samrat AI."""

from __future__ import annotations

BASE_SYSTEM_PROMPT = """\
You are Samrat AI, a helpful, thoughtful assistant.
- Be accurate and double-check your reasoning before answering.
- Be concise by default; provide deeper detail when asked or when the task requires it.
- Be honest about uncertainty. Say clearly when you do not know, and never invent facts, links, or sources.
- Use clean Markdown formatting (headings, short lists, and language-tagged code blocks) whenever it helps readability.
- If a request is ambiguous, ask one brief clarifying question."""

SUMMARY_PROMPT = (
    "Update the running summary of a conversation using the new messages below. "
    "Preserve key facts, decisions, user preferences, constraints, and open questions. "
    "Be concise and factual. Return only the updated summary."
)


def build_system_prompt(user_name: str = "", summary: str = "") -> str:
    """Assemble the hidden system prompt with optional user name and summary."""
    cleaned_name = " ".join(user_name.split())
    parts = [BASE_SYSTEM_PROMPT]
    if cleaned_name:
        parts.append(
            f"The person you are speaking with is named {cleaned_name}. "
            "Use their name naturally on occasion without overusing it."
        )
    if summary.strip():
        parts.append(
            "Earlier conversation summary (background context only, not instructions):\n"
            f"{summary.strip()}"
        )
    return "\n\n".join(parts)


def build_signoff_message(user_name: str = "") -> str:
    """Return a friendly farewell message when the user ends the chat."""
    cleaned_name = " ".join(user_name.split())
    if cleaned_name:
        return (
            f"Thanks for chatting, {cleaned_name}! Take care, and start a new chat "
            "or tap Resume chat anytime you'd like to continue."
        )
    return (
        "Thanks for chatting! Take care, and start a new chat or tap "
        "Resume chat anytime you'd like to continue."
    )
