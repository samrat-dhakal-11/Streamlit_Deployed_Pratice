"""Unit tests for rolling memory summarization using a fake model."""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from samrat_ai.core.memory import build_context, should_summarize, update_summary
from samrat_ai.storage.repository import Conversation


@dataclass
class FakeResponse:
    """Minimal stand-in for a LangChain chat model response."""

    content: str


class FakeModel:
    """Fake model recording every prompt passed to invoke()."""

    def __init__(self, reply: str = "Updated summary", error: Exception | None = None) -> None:
        self.reply = reply
        self.error = error
        self.calls: list[list[BaseMessage]] = []

    def invoke(self, messages: list[BaseMessage]) -> FakeResponse:
        self.calls.append(messages)
        if self.error is not None:
            raise self.error
        return FakeResponse(content=self.reply)


def _conversation_with_n_messages(count: int) -> Conversation:
    messages = [
        {
            "role": "user" if i % 2 == 0 else "assistant",
            "content": f"Message {i}",
        }
        for i in range(count)
    ]
    return Conversation(id="mem-test", messages=messages)


def test_does_not_summarize_below_trigger() -> None:
    """Conversations at or below the trigger skip summarization."""
    conv = _conversation_with_n_messages(12)
    model = FakeModel()

    assert not should_summarize(conv, trigger=12, recent_kept=4)
    assert not update_summary(model, conv, trigger=12, recent_kept=4)
    assert model.calls == []
    assert conv.summary == ""
    assert conv.summarized_count == 0


def test_summarizes_older_messages_and_keeps_recent_verbatim() -> None:
    """Past the trigger, older turns are folded in and recent turns remain intact."""
    conv = _conversation_with_n_messages(14)
    conv.summary = "Earlier facts."
    model = FakeModel(reply="Combined facts and decisions.")

    updated = update_summary(model, conv, trigger=12, recent_kept=4)

    assert updated is True
    assert conv.summary == "Combined facts and decisions."
    assert conv.summarized_count == 10
    assert len(model.calls) == 1
    human_prompt = str(model.calls[0][1].content)
    assert "Earlier facts." in human_prompt
    assert "Message 0" in human_prompt
    assert "Message 9" in human_prompt
    assert "Message 10" not in human_prompt

    context = build_context(conv, user_name="Samrat")
    assert isinstance(context[0], SystemMessage)
    assert "Combined facts and decisions." in str(context[0].content)
    assert "Samrat" in str(context[0].content)
    assert [m.content for m in context[1:]] == [
        "Message 10",
        "Message 11",
        "Message 12",
        "Message 13",
    ]
    assert isinstance(context[1], HumanMessage)
    assert isinstance(context[2], AIMessage)


def test_summarization_failure_keeps_full_history() -> None:
    """If the model raises during summarization, full history stays unchanged."""
    conv = _conversation_with_n_messages(15)
    model = FakeModel(error=RuntimeError("API temporarily down"))

    updated = update_summary(model, conv, trigger=12, recent_kept=4)

    assert updated is False
    assert conv.summary == ""
    assert conv.summarized_count == 0
    context = build_context(conv, user_name="")
    assert len(context) == 16  # 1 system prompt + all 15 messages
    assert "Samrat AI" in str(context[0].content)
    assert "named " not in str(context[0].content)
