"""Tests for SQLite-backed MemoryManager: isolation, persistence, and Gemini metadata."""

from pathlib import Path

from google.genai import types
import pytest

from testpilot.memory import MemoryManager, sqlite_path_from_url
from testpilot.models import (
    LLMFinishReason,
    LLMResponse,
    MessageRole,
    ToolCall,
    ToolExecutionResult,
)


def test_chronological_storage_and_session_isolation() -> None:
    """Messages are stored chronologically and isolated per session."""
    memory = MemoryManager(":memory:")
    try:
        memory.add_user_message("sess_a", "Objective A")
        memory.add_model_response(
            "sess_a",
            LLMResponse(
                text=None,
                tool_calls=[ToolCall(id="fc_1", name="add", arguments={"a": 1, "b": 2})],
                finish_reason=LLMFinishReason.TOOL_CALLS,
                model="gemini-3.8-flash",
            ),
        )
        memory.add_tool_results(
            "sess_a",
            [ToolExecutionResult(tool_call_id="fc_1", tool_name="add", success=True, output=3)],
        )

        memory.add_user_message("sess_b", "Objective B")

        hist_a = memory.get_history("sess_a")
        hist_b = memory.get_history("sess_b")

        assert [m.role for m in hist_a] == [MessageRole.USER, MessageRole.MODEL, MessageRole.TOOL]
        assert hist_a[0].text == "Objective A"
        assert hist_a[1].tool_calls[0].name == "add"
        assert hist_a[2].tool_results[0].output == 3

        assert len(hist_b) == 1
        assert hist_b[0].text == "Objective B"
        assert memory.list_sessions() == ["sess_a", "sess_b"]
        assert memory.count_messages("sess_a") == 3
        assert memory.get_recent_messages("sess_a", 2)[0].role == MessageRole.MODEL

        deleted = memory.clear_session("sess_a")
        assert deleted == 3
        assert memory.get_history("sess_a") == []
        assert memory.count_messages("sess_b") == 1
    finally:
        memory.close()


def test_sqlite_persistence_across_restart_preserves_thought_signature(tmp_path: Path) -> None:
    """Closing and reopening MemoryManager restores history and Gemini thought signatures."""
    db_file = tmp_path / "nested" / "testpilot.db"
    sig = b"opaque-gemini-thought-sig-123"
    raw_content = types.Content(
        role="model",
        parts=[
            types.Part(
                function_call=types.FunctionCall(id="fc_9", name="multiply", args={"a": 5, "b": 6}),
                thought_signature=sig,
            )
        ],
    )

    writer = MemoryManager(db_file)
    writer.add_user_message("run_1", "Multiply 5 by 6")
    writer.add_model_response(
        "run_1",
        LLMResponse(
            tool_calls=[
                ToolCall(id="fc_9", name="multiply", arguments={"a": 5, "b": 6}, provider_call_id="fc_9")
            ],
            finish_reason=LLMFinishReason.TOOL_CALLS,
            model="gemini-3.8-flash",
            raw_model_content=raw_content,
        ),
    )
    writer.close()

    # Simulate application restart with a fresh MemoryManager instance
    reader = MemoryManager(db_file)
    try:
        restored = reader.get_history("run_1")
        assert len(restored) == 2
        assert restored[0].text == "Multiply 5 by 6"
        assert isinstance(restored[1].provider_content, types.Content)
        assert restored[1].provider_content.parts[0].thought_signature == sig
        assert restored[1].tool_calls[0].provider_call_id == "fc_9"
    finally:
        reader.close()


def test_empty_session_id_rejected_and_url_helper() -> None:
    """Blank session_id raises ValueError; sqlite_path_from_url parses SQLite URLs."""
    memory = MemoryManager(":memory:")
    try:
        with pytest.raises(ValueError, match="session_id"):
            memory.add_user_message("   ", "hello")
    finally:
        memory.close()

    assert sqlite_path_from_url("sqlite:///:memory:") == ":memory:"
    assert sqlite_path_from_url("sqlite:///./data/testpilot.db") == "./data/testpilot.db"
