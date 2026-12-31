"""Conversation memory management: rolling summaries and context assembly."""

from __future__ import annotations

import logging
from typing import Protocol

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)

from samrat_ai.config.settings import RECENT_MESSAGES_KEPT, SUMMARY_TRIGGER
from samrat_ai.core.prompts import SUMMARY_PROMPT, build_system_prompt
from samrat_ai.storage.repository import Conversation

logger = logging.getLogger(__name__)


class InvokableModel(Protocol):
    """Minimal protocol for a model capable of synchronous invocation."""

    def invoke(self, messages: list[BaseMessage]) -> object: ...


def should_summarize(
    conversation: Conversation,
    trigger: int = SUMMARY_TRIGGER,
    recent_kept: int = RECENT_MESSAGES_KEPT,
) -> bool:
    """Return True when unsummarized history exceeds the trigger threshold."""
    total = len(conversation.messages)
    cutoff = total - recent_kept
    unsummarized = total - conversation.summarized_count
    return unsummarized > trigger and cutoff > conversation.summarized_count


def update_summary(
    model: InvokableModel,
    conversation: Conversation,
    trigger: int = SUMMARY_TRIGGER,
    recent_kept: int = RECENT_MESSAGES_KEPT,
) -> bool:
    """Fold older messages (plus any prior summary) into the rolling summary.

    Returns True if the summary was updated. On any failure, leaves the
    conversation unchanged and returns False so chat continues uninterrupted.
    """
    if not should_summarize(conversation, trigger=trigger, recent_kept=recent_kept):
        return False

    cutoff = len(conversation.messages) - recent_kept
    slice_to_summarize = conversation.messages[conversation.summarized_count:cutoff]
    transcript = "\n".join(
        f"{msg['role']}: {msg['content']}" for msg in slice_to_summarize
    )
    prompt_body = (
        f"Current summary:\n{conversation.summary.strip() or 'None'}\n\n"
        f"New messages:\n{transcript}"
    )

    try:
        response = model.invoke(
            [
                SystemMessage(content=SUMMARY_PROMPT),
                HumanMessage(content=prompt_body),
            ]
        )
        new_summary = str(getattr(response, "content", "")).strip()
    except Exception as err:
        logger.warning("Summarization failed (%s); keeping full history", type(err).__name__)
        return False

    if not new_summary:
        return False

    conversation.summary = new_summary
    conversation.summarized_count = cutoff
    return True


def build_context(
    conversation: Conversation,
    user_name: str = "",
) -> list[BaseMessage]:
    """Build model input messages: hidden system prompt/summary + recent turns."""
    system_content = build_system_prompt(
        user_name=user_name,
        summary=conversation.summary,
    )
    role_map = {"user": HumanMessage, "assistant": AIMessage}
    start = min(max(conversation.summarized_count, 0), len(conversation.messages))
    recent = [
        role_map[msg["role"]](content=msg["content"])
        for msg in conversation.messages[start:]
        if msg.get("role") in role_map and isinstance(msg.get("content"), str)
    ]
    return [SystemMessage(content=system_content), *recent]
