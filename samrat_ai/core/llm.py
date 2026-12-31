"""Groq chat client creation, streaming, and safe error translation."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol

import groq
from langchain_core.messages import BaseMessage
from langchain_groq import ChatGroq


class StreamingChatModel(Protocol):
    """Minimal protocol for chat models used by core helpers and tests."""

    def stream(self, messages: list[BaseMessage]) -> Iterator[object]: ...
    def invoke(self, messages: list[BaseMessage]) -> object: ...


def create_chat_model(
    api_key: str,
    model_name: str,
    temperature: float,
    timeout_seconds: float = 60.0,
    max_retries: int = 2,
) -> ChatGroq:
    """Instantiate a configured ChatGroq client."""
    return ChatGroq(
        model=model_name,
        api_key=api_key,
        temperature=temperature,
        timeout=timeout_seconds,
        max_retries=max_retries,
    )


def stream_reply(
    model: StreamingChatModel, context: list[BaseMessage]
) -> Iterator[str]:
    """Yield non-empty text chunks from the model stream."""
    for chunk in model.stream(context):
        content = getattr(chunk, "content", "")
        if content:
            yield str(content)


def friendly_error(error: Exception) -> str:
    """Translate an API exception into a short, safe user-facing message."""
    # Order matters: APITimeoutError subclasses APIConnectionError.
    known: tuple[tuple[type[BaseException], str], ...] = (
        (
            groq.AuthenticationError,
            "The API key was rejected. Please verify GROQ_API_KEY in secrets or .env.",
        ),
        (
            groq.PermissionDeniedError,
            "This API key does not have access to the configured model.",
        ),
        (
            groq.NotFoundError,
            "The configured model is currently unavailable.",
        ),
        (
            groq.RateLimitError,
            "Rate limit reached. Please wait a moment and try again.",
        ),
        (
            groq.APITimeoutError,
            "The request timed out. Please retry.",
        ),
        (
            groq.APIConnectionError,
            "Could not reach Groq right now. Check your connection and retry.",
        ),
        (
            groq.BadRequestError,
            "The request could not be processed. Try starting a new chat.",
        ),
    )
    for error_type, message in known:
        if isinstance(error, error_type):
            return message
    return "Something went wrong while generating a reply. Please retry."
