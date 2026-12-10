"""Tests for ContextManager: token budgets, compaction, and Gemini protocol integrity."""

from types import SimpleNamespace

from google.genai import types

from testpilot.config import Settings
from testpilot.context import ContextConfig, ContextManager
from testpilot.llm import GeminiLLMClient
from testpilot.memory import MemoryManager
from testpilot.models import (
    LLMFinishReason,
    LLMMessage,
    LLMResponse,
    MessageRole,
    ToolCall,
    ToolExecutionResult,
)


def _make_turn(step: int, *, sig: bytes | None = None) -> tuple[LLMMessage, LLMMessage]:
    """Build a paired (MODEL function_call, TOOL function_response) turn."""
    call_id = f"fc_{step}"
    fc_part = types.Part(
        function_call=types.FunctionCall(
            id=call_id,
            name="inspect",
            args={"step": step, "payload": "x" * 160},
        ),
        thought_signature=sig,
    )
    raw_content = types.Content(role="model", parts=[fc_part])
    model_msg = LLMMessage(
        role=MessageRole.MODEL,
        tool_calls=[
            ToolCall(
                id=call_id,
                name="inspect",
                arguments={"step": step, "payload": "x" * 160},
                provider_call_id=call_id,
            )
        ],
        provider_content=raw_content,
    )
    tool_msg = LLMMessage(
        role=MessageRole.TOOL,
        tool_results=[
            ToolExecutionResult(
                tool_call_id=call_id,
                tool_name="inspect",
                success=True,
                output={"step": step, "summary": "y" * 160},
                metadata={"provider_call_id": call_id},
            )
        ],
    )
    return model_msg, tool_msg


def test_context_without_compaction_preserves_full_history() -> None:
    """When history fits in budget, all messages are included without compaction."""
    memory = MemoryManager(":memory:")
    try:
        memory.add_user_message("s1", "Check homepage links")
        m1, t1 = _make_turn(1, sig=b"sig-1")
        memory.add_message("s1", m1)
        memory.add_message("s1", t1)

        cm = ContextManager(ContextConfig(max_context_tokens=10000))
        window = cm.build_context(
            memory.get_history("s1"),
            system_instruction="You are TestPilot.",
        )

        assert window.was_compacted is False
        assert window.compacted_messages == 0
        assert window.included_messages == 3
        assert window.system_instruction == "You are TestPilot."
        assert [m.role for m in window.messages] == [
            MessageRole.USER,
            MessageRole.MODEL,
            MessageRole.TOOL,
        ]
    finally:
        memory.close()


def test_compaction_preserves_goal_recent_pairs_and_full_storage() -> None:
    """Compaction drops older turns atomically, keeps goal + recent turns, and leaves DB intact."""
    memory = MemoryManager(":memory:")
    try:
        memory.add_user_message("s2", "Original QA objective: verify checkout")
        for step in range(1, 5):
            m, t = _make_turn(step, sig=f"sig-{step}".encode())
            memory.add_message("s2", m)
            memory.add_message("s2", t)

        # Total = 1 user + 8 turn messages = 9 messages.
        # Budget allows system + goal + ~1-2 recent (model, tool) pairs, forcing compaction.
        cm = ContextManager(ContextConfig(max_context_tokens=300, min_recent_units=1))
        full_history = memory.get_history("s2")
        window = cm.build_context(
            full_history,
            system_instruction="System QA prompt.",
        )

        assert window.was_compacted is True
        assert window.compacted_messages > 0
        assert window.total_history_messages == 9
        # Full history in MemoryManager must remain untouched
        assert memory.count_messages("s2") == 9

        # Original user goal is preserved at index 0
        assert window.messages[0].role == MessageRole.USER
        assert window.messages[0].text == "Original QA objective: verify checkout"

        # Every MODEL message in the compacted window is paired with its TOOL message
        tail = window.messages[1:]
        assert len(tail) % 2 == 0
        for idx in range(0, len(tail), 2):
            assert tail[idx].role == MessageRole.MODEL
            assert tail[idx + 1].role == MessageRole.TOOL
            assert tail[idx].tool_calls[0].id == tail[idx + 1].tool_results[0].tool_call_id

        # Most recent turn (step 4) and its thought_signature are preserved
        assert tail[-2].tool_calls[0].id == "fc_4"
        assert tail[-2].provider_content.parts[0].thought_signature == b"sig-4"

        # Verify compacted window converts cleanly to valid Gemini contents
        gemini_client = GeminiLLMClient(Settings(_env_file=None), sdk_client=SimpleNamespace())
        gemini_contents = gemini_client.build_contents(window.messages)
        assert gemini_contents[0].role == "user"
        assert gemini_contents[-2].role == "model"
        assert gemini_contents[-2].parts[0].thought_signature == b"sig-4"
        assert gemini_contents[-1].role == "user"
        assert gemini_contents[-1].parts[0].function_response.id == "fc_4"
    finally:
        memory.close()
