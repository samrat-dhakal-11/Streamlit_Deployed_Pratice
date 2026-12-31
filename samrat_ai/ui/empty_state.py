"""Centered empty state with glowing logo, greeting, and suggestions."""

from __future__ import annotations

from collections.abc import Callable

import streamlit as st

from samrat_ai.config.settings import SUGGESTIONS
from samrat_ai.ui.theme import get_logo_svg


def render_empty_state(user_name: str, on_select_prompt: Callable[[str], None]) -> None:
    """Show the welcome screen with logo, greeting, and tap-to-send suggestions."""
    cleaned_name = " ".join(user_name.split())
    greeting = f"Hi {cleaned_name}, how can I help?" if cleaned_name else "How can I help?"
    logo_markup = f'<div class="sa-empty-logo">{get_logo_svg()}</div>'

    with st.container(key="sa_empty"):
        st.markdown(logo_markup, unsafe_allow_html=True)
        # Render greeting via native widget so user text never enters raw HTML.
        st.subheader(greeting, anchor=False)
        st.caption("Ask anything, write, summarize, or learn step by step.")
        columns = st.columns(2)
        for index, suggestion in enumerate(SUGGESTIONS):
            columns[index % 2].button(
                suggestion,
                key=f"sa_suggest_{index}",
                on_click=on_select_prompt,
                args=(suggestion,),
                width="stretch",
            )
