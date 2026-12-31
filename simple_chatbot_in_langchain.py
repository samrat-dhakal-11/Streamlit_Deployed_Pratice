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


# --------------------------------------------------------------------------
# CSS: all custom styling lives in this block
# --------------------------------------------------------------------------

CSS = """<style>
:root { --accent: #0f766e;
  --line: color-mix(in srgb, currentColor 16%, transparent);
  --fill: color-mix(in srgb, currentColor 7%, transparent); }
.stApp :is(p, li, h3, button, input, textarea) {
  font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif !important; }
.stElementContainer:has(style) { display: none; }

/* Top bar */
[data-testid="stHeader"] { border-bottom: 1px solid var(--line); }
[data-testid="stHeader"]::after { content: "Chat Assistant"; position: absolute;
  top: 50%; left: 50%; transform: translate(-50%, -50%);
  font-size: .9rem; font-weight: 600; pointer-events: none; }
[data-testid="stToolbarActions"], [data-testid="stAppDeployButton"],
[data-testid="stMainMenu"], [data-testid="stDecoration"] { display: none; }
[data-testid="stExpandSidebarButton"] { width: 44px; height: 44px; }
[data-testid="stExpandSidebarButton"] > * { display: none; }
[data-testid="stExpandSidebarButton"]::before { content: "☰"; font-size: 1.3rem; }
.st-key-new_chat { position: fixed; right: .75rem; z-index: 999991;
  top: calc(.5rem + env(safe-area-inset-top, 0px)); width: auto !important; }

/* Chat column and input bar */
[data-testid="stMainBlockContainer"] { max-width: 760px; padding: 4.5rem 1rem 2rem; }
[data-testid="stBottomBlockContainer"] { max-width: 760px;
  padding: .5rem 1rem calc(.75rem + env(safe-area-inset-bottom, 0px)); }
[data-testid="stChatInput"] > div { border: 1px solid var(--line); border-radius: 1.6rem; }
[data-testid="stChatInput"] > div:focus-within { border-color: var(--accent); }
[data-testid="stChatInput"] textarea { font-size: 16px; }
[data-testid="stChatInputSubmitButton"] { min-width: 44px; min-height: 44px; border-radius: 50%; }

/* Messages */
[data-testid="stChatMessage"] { background: transparent; padding: .35rem 0; line-height: 1.65; }
[data-testid="stChatMessageAvatarCustom"] { background: var(--accent); color: #fff; border-radius: 50%; }
[data-testid="stChatMessageAvatarUser"] { display: none; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) { justify-content: flex-end; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"])
  [data-testid="stChatMessageContent"] { flex: 0 1 auto; width: fit-content;
  max-width: 85%; margin: 0; padding: .6rem 1rem; border-radius: 1.25rem; background: var(--fill); }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"])
  :is(p:last-child, [data-testid="stMarkdownContainer"]) { margin-bottom: 0; }

/* Code blocks: dark in both themes */
[data-testid="stCode"] pre { background: #1e1f24 !important; border-radius: .75rem; }
[data-testid="stCode"] :is(code, .token) { color: #e4e4e7 !important; background: transparent !important; }
[data-testid="stCode"] .token.comment { color: #9599a2 !important; }
[data-testid="stCode"] .token:is(.keyword, .boolean) { color: #c4a7e7 !important; }
[data-testid="stCode"] .token.string { color: #a6da95 !important; }
[data-testid="stCode"] .token.number { color: #f5a97f !important; }
[data-testid="stCode"] .token:is(.function, .class-name) { color: #8aadf4 !important; }
[data-testid="stCode"] button { min-width: 44px; min-height: 44px;
  color: #e4e4e7 !important; background: #2c2e35 !important; }
[data-testid="stCode"] div:has(button) { background: transparent !important; box-shadow: none !important; }
@media (hover: none) { [data-testid="stCode"] div:has(> [data-testid="stCodeCopyButton"]) {
  opacity: 1 !important; } }

/* Empty state and buttons */
.st-key-empty { text-align: center; padding-top: 10vh; }
.st-key-empty :is(h3, [data-testid="stCaptionContainer"]) { text-align: center; width: 100%; }
[class*="st-key-suggest_"] button { min-height: 4rem; border-radius: 1rem; }
.stButton button, .stDownloadButton button,
[data-testid="stSidebarCollapseButton"] button { min-height: 44px; min-width: 44px; }
[data-testid="stTextInputRootElement"] { min-height: 44px; }

/* Settings drawer */
[data-testid="stSidebar"] h3 { font-size: .85rem; opacity: .65; padding: .75rem 0 0; }
[data-testid="stSidebar"][data-collapsed="false"] { z-index: 999995; }
@media (max-width: 768px) { [data-testid="stSidebar"][data-collapsed="false"] {
  width: min(85vw, 320px) !important; min-width: 0 !important;
  box-shadow: 0 0 0 100vmax rgba(0, 0, 0, .45); } }

/* Typing indicator */
.typing span { display: inline-block; width: 7px; height: 7px; margin: 0 2px;
  border-radius: 50%; background: currentColor; animation: blink 1.2s infinite; }
.typing span:nth-child(2) { animation-delay: .2s; }
.typing span:nth-child(3) { animation-delay: .4s; }
@keyframes blink { 0%, 60%, 100% { opacity: .2; } 30% { opacity: .9; } }
@media (prefers-reduced-motion: reduce) { .typing span { animation: none; opacity: .5; } }
</style>"""

TYPING_HTML = (
    '<div class="typing" aria-label="Assistant is typing">'
    "<span></span><span></span><span></span></div>"
)
AVATAR = ":material/auto_awesome:"
SUGGESTIONS = (
    "Explain how an API works",
    "Draft a polite follow-up email",
    "Help me debug a Python error",
    "Plan a week of learning Streamlit",
)


@st.dialog("Delete this chat?")
def confirm_clear_dialog() -> None:
    """Ask before permanently deleting the conversation."""
    st.write(
        "This permanently deletes the saved conversation. To keep a copy, "
        "cancel and download it from settings first."
    )
    cancel, confirm = st.columns(2)
    if cancel.button("Cancel", width="stretch"):
        st.rerun()
    if confirm.button("Delete chat", type="primary", width="stretch"):
        st.session_state.session = ChatSession()
        persist(st.session_state.session)
        st.rerun()


def render_sidebar(session: ChatSession) -> str:
    """Draw the settings drawer and return the sanitized user name."""
    count = len(session.messages)
    with st.sidebar:
        st.subheader("Profile", anchor=False)
        raw_name = st.text_input(
            "Your name", value="User", max_chars=SETTINGS.max_name_chars
        )
        st.subheader("Conversation", anchor=False)
        st.caption(f"{count} message{'' if count == 1 else 's'}")
        if st.button(
            "Clear conversation",
            icon=":material/delete:",
            disabled=not (session.messages or session.summary),
            width="stretch",
        ):
            confirm_clear_dialog()
        st.subheader("Export", anchor=False)
        st.download_button(
            "Download as Markdown",
            data=to_markdown(session),
            file_name="chat_transcript.md",
            mime="text/markdown",
            icon=":material/download:",
            on_click="ignore",
            disabled=not session.messages,
            width="stretch",
        )
        st.caption(f"Model: {SETTINGS.model_name}")
    return " ".join(raw_name.split()) or "User"


def render_new_chat(session: ChatSession) -> None:
    """Draw the top-bar action for starting over."""
    if st.button(
        "New chat",
        key="new_chat",
        icon=":material/edit_square:",
        disabled=not (session.messages or session.summary),
    ):
        confirm_clear_dialog()


def queue_prompt(text: str) -> None:
    """Send a suggested prompt on the next run."""
    st.session_state.pending = text


def render_empty_state(name: str) -> None:
    """Show the greeting and suggested prompts."""
    with st.container(key="empty"):
        if name != "User":
            st.caption(f"Hi {name}")
        st.subheader("How can I help you today?", anchor=False)
        columns = st.columns(2)
        for index, text in enumerate(SUGGESTIONS):
            columns[index % 2].button(
                text,
                key=f"suggest_{index}",
                on_click=queue_prompt,
                args=(text,),
                width="stretch",
            )


def render_history(session: ChatSession) -> None:
    """Show the conversation so far."""
    for message in session.messages:
        avatar = AVATAR if message["role"] == "assistant" else None
        with st.chat_message(message["role"], avatar=avatar):
            st.markdown(message["content"])


def respond(model: ChatGroq, session: ChatSession, name: str) -> None:
    """Stream an answer to the latest user message, then refresh."""
    st.session_state.error = None
    try:
        with st.chat_message("assistant", avatar=AVATAR):
            indicator = st.empty()
            indicator.markdown(TYPING_HTML, unsafe_allow_html=True)
            try:
                update_summary(model, session)
            except groq.GroqError:
                logger.warning("Summary failed; sending full context")
            chunks = stream_reply(model, build_context(session, name))
            first = next(chunks, "")
            indicator.empty()
            reply = st.write_stream(chain([first], chunks), cursor="▍")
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
    st.set_page_config(
        page_title="Chat Assistant",
        page_icon="💬",
        initial_sidebar_state="collapsed",
    )
    st.markdown(CSS, unsafe_allow_html=True)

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
    render_new_chat(session)

    # Read input before drawing so the greeting disappears on first send.
    # st.chat_input stays pinned to the bottom wherever it is called.
    pending = st.session_state.pop("pending", None)
    typed = st.chat_input(
        "Chat ended" if session.ended else "Message the assistant",
        max_chars=SETTINGS.max_input_chars,
        disabled=session.ended,
    )
    prompt = None if session.ended else pending or typed

    if st.session_state.load_warning:
        st.warning(st.session_state.load_warning)
    if st.session_state.get("save_failed"):
        st.warning("Couldn't save the chat. Check the folder's permissions.")

    if session.messages:
        render_history(session)
    elif prompt is None and not session.ended:
        render_empty_state(name)

    if session.ended:
        st.success(
            "Chat ended. Download the transcript from settings, or resume.",
            icon="✅",
        )
        if st.button("Resume chat"):
            session.ended = False
            persist(session)
            st.rerun()

    if prompt is not None:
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
