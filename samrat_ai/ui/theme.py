"""Theme token resolution, CSS injection, and static brand SVG helpers."""

from __future__ import annotations

from functools import lru_cache

import streamlit as st

from samrat_ai.config.settings import (
    DARK_TOKENS,
    LIGHT_TOKENS,
    LOGO_PATH,
    STYLES_PATH,
)


@lru_cache(maxsize=1)
def _load_styles_css() -> str:
    """Read the static stylesheet from disk."""
    return STYLES_PATH.read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def get_logo_svg() -> str:
    """Return the fixed Samrat AI SVG spark markup."""
    return LOGO_PATH.read_text(encoding="utf-8")


def _active_theme_type() -> str | None:
    """Detect the active Streamlit theme ('light' or 'dark') when available."""
    try:
        theme = st.context.theme
        theme_type = getattr(theme, "type", None)
        if theme_type in ("light", "dark"):
            return theme_type
    except (AttributeError, RuntimeError):
        return None
    return None


def _build_token_override_css(theme_type: str | None) -> str:
    """Generate :root CSS variables matching the active Streamlit theme."""
    if theme_type is None:
        return ""
    tokens = DARK_TOKENS if theme_type == "dark" else LIGHT_TOKENS
    return (
        ":root {"
        f" --sa-bg: {tokens['bg']};"
        f" --sa-surface: {tokens['surface']};"
        f" --sa-border: {tokens['border']};"
        f" --sa-text: {tokens['text']};"
        f" --sa-muted: {tokens['muted']};"
        f" --sa-link: {tokens['link']};"
        f" --sa-glow: {tokens['glow']};"
        f" --sa-focus-ring: {tokens['focus_ring']};"
        f" --sa-active-bg: {tokens['active_bg']};"
        " }"
    )


def inject_theme() -> None:
    """Inject static application CSS and active theme variable overrides."""
    base_css = _load_styles_css()
    overrides = _build_token_override_css(_active_theme_type())
    st.markdown(f"<style>{base_css}\n{overrides}</style>", unsafe_allow_html=True)
