"""Sidebar navigation: New chat, search, recent chats, and settings."""

from __future__ import annotations

from collections.abc import Callable

import streamlit as st

from samrat_ai.config.settings import APP_NAME, MAX_NAME_CHARS, MODEL_NAME
from samrat_ai.storage.export import conversation_to_markdown, export_filename
from samrat_ai.storage.repository import Conversation, search_conversations
from samrat_ai.ui.dialogs import confirm_clear_dialog


def render_sidebar(
    conversations: list[Conversation],
    active_conversation: Conversation,
    user_name: str,
    on_new_chat: Callable[[], None],
    on_select_chat: Callable[[str], None],
    on_clear_chat: Callable[[], None],
) -> str:
    """Render the collapsible sidebar and return the sanitized user name."""
    with st.sidebar:
        if st.button(
            "New chat",
            key="sa_sidebar_new_chat",
            icon=":material/edit_square:",
            width="stretch",
        ):
            on_new_chat()

        query = st.text_input(
            "Search chats",
            placeholder="Search recent chats",
            label_visibility="collapsed",
            key="sa_search",
        )

        st.markdown('<div class="sa-sidebar-section">Recent chats</div>', unsafe_allow_html=True)
        filtered = search_conversations(conversations, query)
        if not filtered:
            st.markdown('<div class="sa-muted-caption">No matching chats.</div>', unsafe_allow_html=True)
        else:
            for conv in filtered:
                is_active = conv.id == active_conversation.id
                key = (
                    f"sa_conv_item_active_{conv.id}"
                    if is_active
                    else f"sa_conv_item_{conv.id}"
                )
                label = conv.title if conv.messages else "New chat"
                if st.button(
                    label,
                    key=key,
                    width="stretch",
                ):
                    on_select_chat(conv.id)

        st.divider()
        st.markdown('<div class="sa-sidebar-section">Settings</div>', unsafe_allow_html=True)

        raw_name = st.text_input(
            "Your name",
            value=user_name,
            placeholder="Optional",
            max_chars=MAX_NAME_CHARS,
            key="sa_user_name",
        )

        has_messages = bool(active_conversation.messages)
        st.download_button(
            "Download as Markdown",
            data=conversation_to_markdown(active_conversation, app_name=APP_NAME),
            file_name=export_filename(active_conversation),
            mime="text/markdown",
            icon=":material/download:",
            on_click="ignore",
            disabled=not has_messages,
            width="stretch",
            key="sa_download_md",
        )

        if st.button(
            "Clear conversation",
            icon=":material/delete:",
            disabled=not (has_messages or active_conversation.summary),
            width="stretch",
            key="sa_clear_chat",
        ):
            confirm_clear_dialog(on_clear_chat)

        st.caption(f"Model: {MODEL_NAME}")

    return " ".join(raw_name.split())
