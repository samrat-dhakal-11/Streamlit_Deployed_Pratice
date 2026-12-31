"""Slim single-row header for Samrat AI."""

from __future__ import annotations

from collections.abc import Callable

import streamlit as st

from samrat_ai.config.settings import APP_NAME
from samrat_ai.ui.theme import get_logo_svg


def render_header(on_new_chat: Callable[[], None]) -> None:
    """Render a compact single-row header with brand mark and New chat button."""
    brand_html = f'<div class="sa-brand-title">{get_logo_svg()}<span>{APP_NAME}</span></div>'
    with st.container(
        key="sa_header",
        horizontal=True,
        horizontal_alignment="distribute",
        vertical_alignment="center",
        gap="small",
    ):
        st.markdown(brand_html, unsafe_allow_html=True)
        if st.button(
            "New chat",
            key="sa_header_new_chat",
            icon=":material/edit_square:",
        ):
            on_new_chat()
