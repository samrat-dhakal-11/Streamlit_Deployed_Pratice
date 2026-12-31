"""Chat message rendering, streaming replies, regenerate, and error retry."""

from __future__ import annotations

import logging
from collections.abc import Callable
from itertools import chain

import streamlit as st

from samrat_ai.config.settings import (
    LOGO_PATH,
    MAX_INPUT_CHARS,
    RECENT_MESSAGES_KEPT,
    SUMMARY_TRIGGER,
)
from samrat_ai.core.llm import StreamingChatModel, friendly_error, stream_reply
from samrat_ai.core.memory import build_context, update_summary
from samrat_ai.storage.repository import Conversation

logger = logging.getLogger(__name__)

# Fixed HTML only — never interpolated with user or model text.
TYPING_HTML = (
    '<div class="sa-typing" role="status" aria-label="Samrat AI is typing">'
    "<span></span><span></span><span></span></div>"
)


def validate_input(raw: str, max_chars: int = MAX_INPUT_CHARS) -> tuple[str, str | None]:
    """Sanitize input text and enforce non-empty and length constraints."""
    cleaned = raw.replace("\x00", "").strip()
    if not cleaned:
        return "", "Type a message before sending."
    if len(cleaned) > max_chars:
        return "", f"Messages are limited to {max_chars:,} characters."
    return cleaned, None


def render_messages(
    conversation: Conversation,
    on_regenerate: Callable[[], None],
) -> None:
    """Display the conversation history and Regenerate on the last reply."""
    avatar_path = str(LOGO_PATH)
    last_index = len(conversation.messages) - 1

    for idx, msg in enumerate(conversation.messages):
        role = msg["role"]
        avatar = avatar_path if role == "assistant" else None
        with st.chat_message(role, avatar=avatar):
            st.markdown(msg["content"])

        if (
            idx == last_index
            and role == "assistant"
            and not conversation.ended
            and _has_preceding_user_message(conversation.messages)
        ):
            with st.container(key="sa_regenerate_row"):
                if st.button(
                    "Regenerate",
                    key="sa_regenerate_btn",
                    icon=":material/refresh:",
                ):
                    on_regenerate()


def _has_preceding_user_message(messages: list[dict[str, str]]) -> bool:
    """Return True when the message right before the last reply is from the user."""
    return len(messages) >= 2 and messages[-2]["role"] == "user"


def stream_assistant_reply(
    model: StreamingChatModel,
    conversation: Conversation,
    user_name: str,
) -> tuple[str | None, str | None]:
    """Stream an assistant reply into the chat area.

    Returns (reply_text, error_message). On error, nothing is appended to the
    conversation history.
    """
    avatar_path = str(LOGO_PATH)
    try:
        with st.chat_message("assistant", avatar=avatar_path):
            indicator = st.empty()
            indicator.markdown(TYPING_HTML, unsafe_allow_html=True)

            # Summarization failures are caught inside update_summary().
            update_summary(
                model,
                conversation,
                trigger=SUMMARY_TRIGGER,
                recent_kept=RECENT_MESSAGES_KEPT,
            )

            context = build_context(conversation, user_name=user_name)
            chunks = stream_reply(model, context)
            first_chunk = next(chunks, "")
            indicator.empty()
            if not first_chunk:
                raise ValueError("Empty model response")
            full_reply = st.write_stream(chain([first_chunk], chunks), cursor="▍")

        text = str(full_reply).strip()
        if not text:
            raise ValueError("Empty model response")
        return text, None
    except Exception as err:  # UI boundary: never expose keys or stack traces.
        logger.error("Model request failed: %s", type(err).__name__)
        return None, friendly_error(err)


def render_error_with_retry(
    message: str,
    on_retry: Callable[[], None],
) -> None:
    """Show a short friendly error notice with a Retry action."""
    st.error(message)
    if st.button("Retry", key="sa_retry_btn", icon=":material/refresh:"):
        on_retry()
