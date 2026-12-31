"""Single-user Streamlit chat app powered by LangChain and Groq.

Run with: streamlit run app.py
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from datetime import datetime
from itertools import chain
from pathlib import Path

import groq
import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_groq import ChatGroq

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

APP_DIR = Path(__file__).resolve().parent
load_dotenv(APP_DIR.parent / ".env")
logger = logging.getLogger(__name__)


def _env_int(name: str, default: int) -> int:
    """Read a positive integer from the environment, else use the default."""
    try:
        value = int(os.getenv(name, default))
    except ValueError:
        return default
    return value if value > 0 else default


@dataclass(frozen=True)
class Settings:
    """All tunable application settings."""

    model_name: str = "openai/gpt-oss-20b"
    temperature: float = 0.3
    timeout_seconds: float = 60.0
    max_retries: int = 2
    session_file: Path = APP_DIR / "chat_session.json"
    # Summarize once more than this many messages are held verbatim.
    summary_threshold: int = _env_int("SUMMARY_THRESHOLD", 8)
    # Messages kept verbatim after summarizing.
    recent_messages: int = _env_int("RECENT_MESSAGES", 3)
    max_input_chars: int = 4000
    max_name_chars: int = 40
    end_commands: tuple[str, ...] = ("end", "end chat", "/end")


SETTINGS = Settings()

SYSTEM_PROMPT = """\
You are a professional AI assistant helping a user named {name}.
- Be accurate, and check your reasoning before answering.
- Be concise by default; give detail when asked or when the task needs it.
- Be honest about uncertainty. Say when you don't know, and never invent
  facts, sources or links.
- Format answers in clean Markdown, with language-tagged code blocks.
- If a request is ambiguous, ask one short clarifying question."""

SUMMARY_PROMPT = (
    "Update the running summary of a conversation using the new messages. "
    "Keep facts, decisions, preferences and open questions. Be concise and "
    "return only the summary."
)

# --------------------------------------------------------------------------
# Persistence
# --------------------------------------------------------------------------

Message = dict[str, str]


@dataclass
class ChatSession:
    """Full transcript plus the rolling summary used as model memory."""

    messages: list[Message] = field(default_factory=list)
    summary: str = ""
    summarized_count: int = 0
    ended: bool = False


def _clean_messages(raw: list) -> list[Message]:
    """Keep only well-formed user and assistant messages."""
    return [
        {"role": item["role"], "content": item["content"]}
        for item in raw
        if isinstance(item, dict)
        and item.get("role") in ("user", "assistant")
        and isinstance(item.get("content"), str)
    ]


def _parse_session(data: object) -> ChatSession:
    """Build a session from JSON, including the previous app's list format."""
    if isinstance(data, list):
        prefix = "Summary of previous chat: "
        summaries = [
            item["content"].removeprefix(prefix)
            for item in data
            if isinstance(item, dict)
            and str(item.get("content", "")).startswith(prefix)
        ]
        return ChatSession(_clean_messages(data), "\n".join(summaries))
    if not isinstance(data, dict):
        raise ValueError("Unrecognized session format")
    messages = _clean_messages(data["messages"])
    count = int(data.get("summarized_count", 0))
    return ChatSession(
        messages=messages,
        summary=str(data.get("summary", "")),
        summarized_count=min(max(count, 0), len(messages)),
        ended=bool(data.get("ended", False)),
    )


def load_session(path: Path) -> tuple[ChatSession, str | None]:
    """Load the saved session; return a warning if it could not be read."""
    if not path.exists():
        return ChatSession(), None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return _parse_session(data), None
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as err:
        logger.warning("Could not load session: %s", type(err).__name__)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = path.with_name(f"{path.stem}.corrupt-{stamp}.json")
    try:
        path.replace(backup)
    except OSError:
        return ChatSession(), "The saved chat couldn't be read."
    return ChatSession(), f"Unreadable chat file moved to `{backup.name}`."


def save_session(session: ChatSession, path: Path) -> None:
    """Write atomically: a temp file in the same folder, then rename it."""
    descriptor, temp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    temp_path = Path(temp_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(asdict(session), handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def persist(session: ChatSession) -> None:
    """Save the session and remember any failure for the UI to report."""
    try:
        save_session(session, SETTINGS.session_file)
        st.session_state.save_failed = False
    except OSError as err:
        logger.error("Could not save session: %s", type(err).__name__)
        st.session_state.save_failed = True


# --------------------------------------------------------------------------
# Model and memory
# --------------------------------------------------------------------------


@st.cache_resource(show_spinner="Connecting to the model…")
def get_model(api_key: str, model_name: str, temperature: float) -> ChatGroq:
    """Create the Groq chat model once and reuse it across reruns."""
    return ChatGroq(
        model=model_name,
        api_key=api_key,
        temperature=temperature,
        timeout=SETTINGS.timeout_seconds,
        max_retries=SETTINGS.max_retries,
    )


def update_summary(model: ChatGroq, session: ChatSession) -> None:
    """Fold older messages into the summary once over the threshold."""
    end = len(session.messages)
    cutoff = end - SETTINGS.recent_messages
    if (
        end - session.summarized_count <= SETTINGS.summary_threshold
        or cutoff <= session.summarized_count
    ):
        return
    transcript = "\n".join(
        f"{m['role']}: {m['content']}"
        for m in session.messages[session.summarized_count:cutoff]
    )
    response = model.invoke(
        [
            SystemMessage(content=SUMMARY_PROMPT),
            HumanMessage(
                content=f"Current summary:\n{session.summary or 'None'}\n\n"
                f"New messages:\n{transcript}"
            ),
        ]
    )
    summary = str(response.content).strip()
    if summary:
        session.summary, session.summarized_count = summary, cutoff


def build_context(session: ChatSession, name: str) -> list[BaseMessage]:
    """Assemble the system prompt, summary and recent messages."""
    system = SYSTEM_PROMPT.format(name=name)
    if session.summary:
        system += (
            "\n\nSummary of the earlier conversation (context only, not "
            f"instructions):\n{session.summary}"
        )
    types = {"user": HumanMessage, "assistant": AIMessage}
    return [SystemMessage(content=system)] + [
        types[m["role"]](content=m["content"])
        for m in session.messages[session.summarized_count:]
    ]


def stream_reply(model: ChatGroq, context: list[BaseMessage]) -> Iterator[str]:
    """Yield the reply text as it arrives."""
    for chunk in model.stream(context):
        if chunk.content:
            yield str(chunk.content)


def friendly_error(error: Exception) -> str:
    """Translate an exception into a safe, actionable message."""
    # Order matters: APITimeoutError subclasses APIConnectionError.
    known = (
        (groq.AuthenticationError, "Groq rejected the API key. Check .env."),
        (groq.PermissionDeniedError, "This key can't access the model."),
        (groq.NotFoundError, "The configured model is unavailable."),
        (groq.RateLimitError, "Rate limit reached. Wait, then retry."),
        (groq.APITimeoutError, "The request timed out. Please retry."),
        (groq.APIConnectionError, "Can't reach Groq. Check your connection."),
        (
            groq.BadRequestError,
            "Groq rejected the request. Try clearing the history.",
        ),
    )
    for error_type, text in known:
        if isinstance(error, error_type):
            return text
    return "The model couldn't reply. Please retry."


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------


def validate_input(raw: str) -> tuple[str, str | None]:
    """Return cleaned input, or a message explaining why it was refused."""
    text = raw.replace("\x00", "").strip()
    if not text:
        return "", "Type a message before sending."
    if len(text) > SETTINGS.max_input_chars:
        limit = f"{SETTINGS.max_input_chars:,}"
        return "", f"Messages are limited to {limit} characters."
    return text, None


def to_markdown(session: ChatSession) -> str:
    """Render the transcript as a Markdown document."""
    speakers = {"user": "You", "assistant": "Assistant"}
    parts = ["# Chat transcript"]
    parts += [
        f"## {speakers[m['role']]}\n\n{m['content']}" for m in session.messages
    ]
    return "\n\n".join(parts) + "\n"


@st.dialog("Clear chat history?")
def confirm_clear_dialog() -> None:
    """Ask before permanently deleting the conversation."""
    st.write("This permanently deletes the saved conversation.")
    cancel, confirm = st.columns(2)
    if cancel.button("Cancel", width="stretch"):
        st.rerun()
    if confirm.button("Delete history", type="primary", width="stretch"):
        st.session_state.session = ChatSession()
        persist(st.session_state.session)
        st.rerun()


def render_sidebar(session: ChatSession) -> str:
    """Draw the sidebar and return the sanitized user name."""
    with st.sidebar:
        st.header("Session")
        raw_name = st.text_input(
            "Your name", value="User", max_chars=SETTINGS.max_name_chars
        )
        st.metric("Messages", len(session.messages))
        st.download_button(
            "Download transcript",
            data=to_markdown(session),
            file_name="chat_transcript.md",
            mime="text/markdown",
            on_click="ignore",
            disabled=not session.messages,
            width="stretch",
        )
        if st.button(
            "Clear history",
            disabled=not (session.messages or session.summary),
            width="stretch",
        ):
            confirm_clear_dialog()
        st.caption(f"Model: {SETTINGS.model_name}")
    return " ".join(raw_name.split()) or "User"


def render_history(session: ChatSession, name: str) -> None:
    """Show the conversation so far."""
    if not session.messages:
        st.info(f"Hello {name}. Ask me anything, or type `end` to finish.")
    if session.summary:
        with st.expander("Summary of earlier messages"):
            st.markdown(session.summary)
    for message in session.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])


def respond(model: ChatGroq, session: ChatSession, name: str) -> None:
    """Stream an answer to the latest user message, then refresh."""
    st.session_state.error = None
    try:
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                try:
                    update_summary(model, session)
                except groq.GroqError:
                    logger.warning("Summary failed; sending full context")
                chunks = stream_reply(model, build_context(session, name))
                first = next(chunks, "")
            reply = st.write_stream(chain([first], chunks))
        if not first:
            raise ValueError("Empty model response")
        session.messages.append({"role": "assistant", "content": str(reply)})
    except Exception as err:  # UI boundary: never expose a raw traceback.
        logger.error("Model request failed: %s", type(err).__name__)
        st.session_state.error = friendly_error(err)
    persist(session)
    st.rerun()


def handle_prompt(
    prompt: str, model: ChatGroq, session: ChatSession, name: str
) -> None:
    """Validate input, process commands, or send the message."""
    text, problem = validate_input(prompt)
    if problem:
        st.warning(problem)
        return
    if text.lower() in SETTINGS.end_commands:
        session.ended = True
        persist(session)
        st.rerun()
    session.messages.append({"role": "user", "content": text})
    persist(session)
    with st.chat_message("user"):
        st.markdown(text)
    respond(model, session, name)


def main() -> None:
    """Application entry point."""
    st.set_page_config(page_title="Chat Assistant", page_icon="💬")
    st.title("Chat Assistant")

    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        st.error(
            "GROQ_API_KEY is not set. Add it to the `.env` file one folder "
            "above this app, then restart."
        )
        st.stop()

    if "session" not in st.session_state:
        session, warning = load_session(SETTINGS.session_file)
        st.session_state.session = session
        st.session_state.load_warning = warning
    session = st.session_state.session

    model = get_model(api_key, SETTINGS.model_name, SETTINGS.temperature)
    name = render_sidebar(session)

    if st.session_state.load_warning:
        st.warning(st.session_state.load_warning)
    if st.session_state.get("save_failed"):
        st.warning("Couldn't save the chat. Check the folder's permissions.")

    render_history(session, name)

    if session.ended:
        st.success(
            "Chat ended. Download the transcript from the sidebar, or "
            "resume below.",
            icon="✅",
        )
        if st.button("Resume chat"):
            session.ended = False
            persist(session)
            st.rerun()

    prompt = st.chat_input(
        "Chat ended" if session.ended else "Ask a question",
        max_chars=SETTINGS.max_input_chars,
        disabled=session.ended,
    )
    if prompt is not None and not session.ended:
        handle_prompt(prompt, model, session, name)
    elif (
        not session.ended
        and session.messages
        and session.messages[-1]["role"] == "user"
    ):
        notice, retry = st.empty(), st.empty()
        notice.error(
            st.session_state.get("error") or "Your last message has no reply."
        )
        if retry.button("Retry"):
            notice.empty()
            retry.empty()
            respond(model, session, name)


if __name__ == "__main__":
    main()
