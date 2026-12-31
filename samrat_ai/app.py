"""Application wiring, caching, and session state for Samrat AI."""

from __future__ import annotations

import logging

import streamlit as st

from samrat_ai.config.settings import (
    APP_NAME,
    CONVERSATIONS_PATH,
    END_COMMANDS,
    LOGO_PATH,
    MAX_INPUT_CHARS,
    MAX_RETRIES,
    MODEL_NAME,
    TEMPERATURE,
    TIMEOUT_SECONDS,
    get_api_key,
    is_persistence_enabled,
)
from samrat_ai.core.llm import create_chat_model
from samrat_ai.core.prompts import build_signoff_message
from samrat_ai.storage.repository import (
    Conversation,
    ensure_title,
    load_conversations,
    new_conversation,
    save_conversations,
    upsert_conversation,
)
from samrat_ai.ui.chat import (
    render_error_with_retry,
    render_messages,
    stream_assistant_reply,
    validate_input,
)
from samrat_ai.ui.empty_state import render_empty_state
from samrat_ai.ui.header import render_header
from samrat_ai.ui.sidebar import render_sidebar
from samrat_ai.ui.theme import inject_theme

logger = logging.getLogger(__name__)


@st.cache_resource(show_spinner="Connecting to Samrat AI…")
def get_cached_model(api_key: str, model_name: str, temperature: float):
    """Create the Groq chat client once and reuse it across reruns."""
    return create_chat_model(
        api_key=api_key,
        model_name=model_name,
        temperature=temperature,
        timeout_seconds=TIMEOUT_SECONDS,
        max_retries=MAX_RETRIES,
    )


def _init_state() -> None:
    """Initialize per-session conversation state (never shared across visitors)."""
    if "conversations" in st.session_state:
        return
    if is_persistence_enabled():
        loaded = load_conversations(CONVERSATIONS_PATH)
    else:
        loaded = []

    if loaded:
        st.session_state.conversations = loaded
        st.session_state.active_id = loaded[0].id
    else:
        first = new_conversation()
        st.session_state.conversations = [first]
        st.session_state.active_id = first.id

    st.session_state.user_name = ""
    st.session_state.pending_prompt = None
    st.session_state.pending_reply = False
    st.session_state.last_error = None


def _get_active_conversation() -> Conversation:
    """Return the active conversation, creating one if missing."""
    conversations: list[Conversation] = st.session_state.conversations
    active_id: str = st.session_state.active_id
    for conv in conversations:
        if conv.id == active_id:
            return conv
    fresh = new_conversation()
    st.session_state.conversations = [fresh, *conversations]
    st.session_state.active_id = fresh.id
    return fresh


def _persist_if_enabled(active: Conversation | None = None) -> None:
    """Update session order and write to disk only when PERSIST_HISTORY=true."""
    if active is not None:
        st.session_state.conversations = upsert_conversation(
            st.session_state.conversations, active
        )
    if not is_persistence_enabled():
        return
    try:
        save_conversations(st.session_state.conversations, CONVERSATIONS_PATH)
        st.session_state.save_failed = False
    except OSError as err:
        logger.error("Could not persist conversations (%s)", type(err).__name__)
        st.session_state.save_failed = True


def _start_new_chat() -> None:
    """Switch to a new empty conversation, reusing an empty one if already active."""
    current = _get_active_conversation()
    if not current.messages and not current.ended:
        st.session_state.last_error = None
        return
    fresh = new_conversation()
    st.session_state.conversations = [fresh, *st.session_state.conversations]
    st.session_state.active_id = fresh.id
    st.session_state.last_error = None
    st.session_state.pending_reply = False
    _persist_if_enabled()
    st.rerun()


def _select_chat(conversation_id: str) -> None:
    """Activate an existing conversation from the sidebar."""
    st.session_state.active_id = conversation_id
    st.session_state.last_error = None
    st.session_state.pending_reply = False
    st.rerun()


def _clear_active_chat() -> None:
    """Reset the active conversation while keeping its slot cleanly."""
    active = _get_active_conversation()
    active.messages = []
    active.summary = ""
    active.summarized_count = 0
    active.title = "New chat"
    active.ended = False
    st.session_state.last_error = None
    st.session_state.pending_reply = False
    _persist_if_enabled(active)


def _queue_prompt(text: str) -> None:
    """Queue a suggestion tap to be sent on the next rerun."""
    st.session_state.pending_prompt = text


def _trigger_regenerate() -> None:
    """Drop the last assistant message and regenerate a fresh reply."""
    active = _get_active_conversation()
    if len(active.messages) >= 2 and active.messages[-1]["role"] == "assistant":
        active.messages.pop()
        # Keep summary cursor within bounds if it ever reached the popped item.
        active.summarized_count = min(active.summarized_count, len(active.messages))
        st.session_state.last_error = None
        st.session_state.pending_reply = True
        _persist_if_enabled(active)
        st.rerun()


def _trigger_retry() -> None:
    """Retry generating a reply for the last unanswered user message."""
    st.session_state.last_error = None
    st.session_state.pending_reply = True
    st.rerun()


def _render_missing_key_setup() -> None:
    """Show a friendly setup message when GROQ_API_KEY is not configured."""
    st.markdown(f"### Welcome to {APP_NAME}")
    st.info(
        "To start chatting, add your **GROQ_API_KEY** and refresh the page:\n\n"
        "- **Streamlit Community Cloud:** App Settings → Secrets → add "
        '`GROQ_API_KEY = "your-key"`\n'
        "- **Local development:** copy `.env.example` to `.env` (or "
        "`.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`) "
        "and paste your key."
    )


def _handle_reply_stream(model, active: Conversation, user_name: str) -> None:
    """Stream and save an assistant reply, or store a safe error message."""
    reply, error = stream_assistant_reply(model, active, user_name)
    if error is not None:
        st.session_state.last_error = error
        _persist_if_enabled(active)
        st.rerun()
    if reply is not None:
        active.messages.append({"role": "assistant", "content": reply})
        st.session_state.last_error = None
        _persist_if_enabled(active)
        st.rerun()


def main() -> None:
    """Configure the page and run the Samrat AI Streamlit interface."""
    st.set_page_config(
        page_title=APP_NAME,
        page_icon=str(LOGO_PATH),
        initial_sidebar_state="collapsed",
    )
    st.logo(str(LOGO_PATH), size="medium", icon_image=str(LOGO_PATH))
    inject_theme()

    api_key = get_api_key("GROQ_API_KEY")
    if not api_key:
        _render_missing_key_setup()
        st.stop()

    _init_state()
    model = get_cached_model(api_key, MODEL_NAME, TEMPERATURE)
    active = _get_active_conversation()

    user_name = render_sidebar(
        conversations=st.session_state.conversations,
        active_conversation=active,
        user_name=st.session_state.user_name,
        on_new_chat=_start_new_chat,
        on_select_chat=_select_chat,
        on_clear_chat=_clear_active_chat,
    )
    st.session_state.user_name = user_name

    render_header(on_new_chat=_start_new_chat)

    if st.session_state.get("save_failed"):
        st.warning("Could not save local history. Check folder permissions.")

    # Read chat input early so the empty state vanishes immediately on send.
    pending = st.session_state.pop("pending_prompt", None)
    placeholder = "Chat ended — tap Resume chat below" if active.ended else f"Message {APP_NAME}"
    typed = st.chat_input(
        placeholder,
        max_chars=MAX_INPUT_CHARS,
        disabled=active.ended,
        key="sa_chat_input",
    )
    prompt = None if active.ended else (pending or typed)

    if active.messages:
        render_messages(active, on_regenerate=_trigger_regenerate)
    elif prompt is None and not active.ended:
        render_empty_state(user_name, on_select_prompt=_queue_prompt)

    if active.ended:
        if st.button("Resume chat", key="sa_resume_btn", icon=":material/play_arrow:"):
            active.ended = False
            st.session_state.last_error = None
            _persist_if_enabled(active)
            st.rerun()

    if prompt is not None:
        cleaned, problem = validate_input(prompt, max_chars=MAX_INPUT_CHARS)
        if problem:
            st.warning(problem)
            return

        active.messages.append({"role": "user", "content": cleaned})
        ensure_title(active)
        st.session_state.last_error = None

        if cleaned.lower() in END_COMMANDS:
            active.messages.append(
                {
                    "role": "assistant",
                    "content": build_signoff_message(user_name),
                }
            )
            active.ended = True
            _persist_if_enabled(active)
            st.rerun()

        _persist_if_enabled(active)
        with st.chat_message("user"):
            st.markdown(cleaned)
        _handle_reply_stream(model, active, user_name)
    elif st.session_state.pop("pending_reply", False):
        _handle_reply_stream(model, active, user_name)
    elif (
        not active.ended
        and active.messages
        and active.messages[-1]["role"] == "user"
        and st.session_state.get("last_error")
    ):
        render_error_with_retry(
            st.session_state.last_error,
            on_retry=_trigger_retry,
        )
