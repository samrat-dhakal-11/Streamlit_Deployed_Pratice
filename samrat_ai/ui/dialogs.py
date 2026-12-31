"""Modal confirmation dialogs for Samrat AI."""

from __future__ import annotations

from collections.abc import Callable

import streamlit as st


@st.dialog("Clear conversation?")
def confirm_clear_dialog(on_confirm: Callable[[], None]) -> None:
    """Confirm before clearing the active conversation messages."""
    st.write(
        "This clears the messages in the current conversation. "
        "To keep a copy, cancel and download the transcript first."
    )
    cancel_col, confirm_col = st.columns(2)
    if cancel_col.button("Cancel", key="sa_dialog_cancel", width="stretch"):
        st.rerun()
    if confirm_col.button(
        "Clear",
        key="sa_dialog_clear",
        type="primary",
        width="stretch",
    ):
        on_confirm()
        st.rerun()
