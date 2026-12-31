"""Unit tests for Markdown transcript export."""

from __future__ import annotations

from samrat_ai.storage.export import conversation_to_markdown, export_filename
from samrat_ai.storage.repository import Conversation


def test_export_includes_brand_and_excludes_summary() -> None:
    """Exported Markdown contains Samrat AI header and hides internal summary."""
    conv = Conversation(
        id="exp1",
        title="Python Decorators",
        created_at="2026-12-31T12:00:00+00:00",
        summary="SECRET_INTERNAL_SUMMARY",
        messages=[
            {"role": "user", "content": "What is a decorator?"},
            {"role": "assistant", "content": "A function that wraps another function."},
            {"role": "system", "content": "HIDDEN_SYSTEM_LINE"},
        ],
    )

    markdown = conversation_to_markdown(conv)

    assert markdown.startswith("# Samrat AI — Python Decorators\n")
    assert "*Created: 2026-12-31T12:00:00+00:00*" in markdown
    assert "## You\n\nWhat is a decorator?" in markdown
    assert "## Samrat AI\n\nA function that wraps another function." in markdown
    assert "SECRET_INTERNAL_SUMMARY" not in markdown
    assert "HIDDEN_SYSTEM_LINE" not in markdown


def test_export_filename_is_slugified_and_safe() -> None:
    """Download filenames strip special characters and carry the Samrat AI prefix."""
    conv = Conversation(title="Hello, World! 2026 / Test?")
    assert export_filename(conv) == "samrat-ai-hello-world-2026-test.md"

    blank = Conversation(title="!!!")
    assert export_filename(blank) == "samrat-ai-chat.md"
