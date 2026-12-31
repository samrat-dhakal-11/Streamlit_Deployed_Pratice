"""Central configuration, paths, and secret lookup for Samrat AI."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import dotenv_values

logger = logging.getLogger(__name__)

# Project root: .../Streamlit_Deployed_Pratice
ROOT_DIR: Path = Path(__file__).resolve().parents[2]
ASSETS_DIR: Path = ROOT_DIR / "assets"
LOGO_PATH: Path = ASSETS_DIR / "logo.svg"
STYLES_PATH: Path = ASSETS_DIR / "styles.css"
DATA_DIR: Path = ROOT_DIR / "data"
CONVERSATIONS_PATH: Path = DATA_DIR / "conversations.json"

# Brand and model constants
APP_NAME: str = "Samrat AI"
MODEL_NAME: str = "openai/gpt-oss-20b"
TEMPERATURE: float = 0.4
TIMEOUT_SECONDS: float = 60.0
MAX_RETRIES: int = 2

# Memory and validation limits
SUMMARY_TRIGGER: int = 12
RECENT_MESSAGES_KEPT: int = 4
MAX_INPUT_CHARS: int = 2000
MAX_NAME_CHARS: int = 40
END_COMMANDS: tuple[str, ...] = ("end", "end chat", "/end")

# Empty-state suggestions (tap to send)
SUGGESTIONS: tuple[str, ...] = (
    "Draft a polite email asking for a meeting reschedule",
    "Explain a Python concept with a short example",
    "Summarize a text into clear bullet points",
    "Plan a study schedule for the next 7 days",
)

# Theme tokens (kept in sync with .streamlit/config.toml)
LIGHT_TOKENS: dict[str, str] = {
    "bg": "#FBF9FD",
    "surface": "#F3EEF8",
    "border": "#E2D9EC",
    "text": "#1C1528",
    "muted": "#6B6280",
    "link": "#B5179E",
    "glow": "rgba(181, 23, 158, 0.22)",
    "focus_ring": "rgba(181, 23, 158, 0.28)",
    "active_bg": "rgba(181, 23, 158, 0.12)",
}

DARK_TOKENS: dict[str, str] = {
    "bg": "#0F0B14",
    "surface": "#1A1523",
    "border": "#2E2540",
    "text": "#F5F3F8",
    "muted": "#9C93AD",
    "link": "#F5F3F8",
    "glow": "rgba(181, 23, 158, 0.34)",
    "focus_ring": "rgba(181, 23, 158, 0.42)",
    "active_bg": "rgba(181, 23, 158, 0.20)",
}


def is_persistence_enabled() -> bool:
    """Return True only when PERSIST_HISTORY is explicitly enabled."""
    value = os.getenv("PERSIST_HISTORY", "false").strip().lower()
    return value in {"1", "true", "yes"}


def _read_streamlit_secret(name: str) -> str:
    """Read a secret from Streamlit without crashing when no secrets file exists."""
    try:
        import streamlit as st

        value = st.secrets.get(name, "")
        return str(value).strip() if value else ""
    except (FileNotFoundError, KeyError, OSError, RuntimeError, AttributeError):
        return ""
    except Exception as err:  # StreamlitSecretNotFoundError varies by version
        logger.debug("Secrets lookup unavailable: %s", type(err).__name__)
        return ""


def _read_dotenv_key(name: str) -> str:
    """Read a key from .env in ROOT_DIR or its parent directory."""
    for candidate in (ROOT_DIR / ".env", ROOT_DIR.parent / ".env"):
        try:
            if candidate.is_file():
                values = dotenv_values(candidate)
                raw = values.get(name)
                if raw and str(raw).strip():
                    return str(raw).strip()
        except OSError as err:
            logger.debug("Could not read dotenv candidate: %s", type(err).__name__)
    return ""


def get_api_key(name: str = "GROQ_API_KEY") -> str:
    """Resolve an API key from st.secrets, environment, or .env files."""
    return (
        _read_streamlit_secret(name)
        or os.getenv(name, "").strip()
        or _read_dotenv_key(name)
    )
