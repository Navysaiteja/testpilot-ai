"""Tests for Orchestrator execution loop, guardrails, persistence, and AgentHarness."""

import asyncio
from pathlib import Path
from types import SimpleNamespace

from google.genai import types
import pytest

from testpilot.config import Settings
from testpilot.harness import AgentHarness
from testpilot.llm import FakeLLMClient, GeminiLLMClient, LLMAuthenticationError
from testpilot.models import (
    AgentConfig,
    AgentEventType,
    AgentRunStatus,
    LLMFinishReason,
    LLMResponse,
    MessageRole,
    TokenUsage,
    ToolCall,
)
from testpilot.persistence import SQLiteRunStore
from testpilot.tools.demo_tools import build_demo_registry


def _offline_settings() -> Settings:
    return Settings(_env_file=None, gemini_model="gemini-3.8-flash")


def test_multistep_calculator_objective_and_persistence(tmp_path: Path) -> None:
    """Completes multi-step objective, persists state/memory, and emits events."""
    db_file = tmp_path / "runs.db"
    fake_llm = FakeLLMClient(
        [
            LLMResponse(
                tool_calls=[ToolCall(id="c1", name="add", arguments={"a": 10, "b": 20})],
                finish_reason=LLMFinishReason.TOOL_CALLS,
                model="gemini-3.8-flash",
                usage=TokenUsage(input_tokens=50, output_tokens=10, total_tokens=60),
            ),
            LLMResponse(
                tool_calls=[ToolCall(id="c2", name="multiply", arguments={"a": 30, "b": 5})],
                finish_reason=LLMFinishReason.TOOL_CALLS,
                model="gemini-3.8-flash",
                usage=TokenUsage(input_tokens=70, output_tokens=10, total_tokens=80),
            ),
            LLMResponse(
                tool_calls=[ToolCall(id="c3", name="subtract", arguments={"a": 150, "b": 15})],
                finish_reason=LLMFinishReason.TOOL_CALLS,
                model="gemini-3.8-flash",
                usage=TokenUsage(input_tokens=90, output_tokens=10, total_tokens=100),
            ),
            LLMResponse(
                text="Final answer: 135",
                tool_calls=[],
                finish_reason=LLMFinishReason.STOP,
                model="gemini-3.8-flash",
                usage=TokenUsage(input_tokens=110, output_tokens=8, total_tokens=118),
            ),
        ]
    )

    async def _run() -> tuple[str, AgentHarness]:
        async with AgentHarness(
            settings=_offline_settings(),
            tool_registry=build_demo_registry(),
            llm_client=fake_llm,
            db_path=db_file,
        ) as harness:
            result = await harness.run_objective(
                "Add 10 and 20, multiply the result by 5, then subtract 15.",
                system_instruction="Use calculator tools.",
            )
            state = result.state
            assert state.status == AgentRunStatus.COMPLETED
            assert state.current_step == 4
            assert state.total_tokens_used == 358
            assert state.summary == "Final answer: 135"
            assert [r.output for r in state.tool_results] == [30.0, 150.0, 135.0]

            event_types = [e.event_type for e in result.events]
            assert AgentEventType.RUN_STARTED in event_types
            assert AgentEventType.STATE_PERSISTED in event_types
            assert AgentEventType.RUN_FINISHED in event_types

            history = harness.get_history(state.run_id)
            assert [m.role for m in history] == [
                MessageRole.USER,
                MessageRole.MODEL,
                MessageRole.TOOL,
                MessageRole.MODEL,
                MessageRole.TOOL,
                MessageRole.MODEL,
                MessageRole.TOOL,
                MessageRole.MODEL,
            ]
            return state.run_id, harness

    run_id, closed_harness = asyncio.run(_run())

    # Verify closed harness rejects new runs
    with pytest.raises(RuntimeError, match="closed"):
        asyncio.run(closed_harness.run_objective("After close"))

    # Verify run state survived restart in SQLite
    reopened_store = SQLiteRunStore(db_file)
    try:
        persisted = reopened_store.get(run_id)
        assert persisted is not None
        assert persisted.status == AgentRunStatus.COMPLETED
        assert persisted.summary == "Final answer: 135"
    finally:
        reopened_store.close()


def test_multiple_tool_calls_and_thought_signature_preservation() -> None:
    """Executes multiple tool calls in one step and preserves Gemini thought_signatures."""
    sig = b"opaque-sig-multi"
    raw_content = types.Content(
        role="model",
        parts=[
            types.Part(
                function_call=types.FunctionCall(id="fc_a", name="add", args={"a": 1, "b": 2}),
                thought_signature=sig,
            ),
            types.Part(
                function_call=types.FunctionCall(id="fc_b", name="multiply", args={"a": 3, "b": 4})
            ),
        ],
    )
    sdk_resp_1 = SimpleNamespace(
        candidates=[SimpleNamespace(content=raw_content, finish_reason="STOP")],
        usage_metadata=SimpleNamespace(prompt_token_count=20, candidates_token_count=10, total_token_count=30),
        response_id="r1",
    )
    sdk_resp_2 = SimpleNamespace(
        candidates=[
            SimpleNamespace(
                content=types.Content(role="model", parts=[types.Part.from_text(text="3 and 12")]),
                finish_reason="STOP",
            )
        ],
        usage_metadata=SimpleNamespace(prompt_token_count=40, candidates_token_count=5, total_token_count=45),
        response_id="r2",
    )

    calls: list[dict] = []

    class _FakeModels:
        def __init__(self) -> None:
            self._resps = [sdk_resp_1, sdk_resp_2]

        async def generate_content(self, *, model: str, contents: object, config: object) -> object:
            calls.append({"contents": contents})
            return self._resps.pop(0)

    sdk_client = SimpleNamespace(aio=SimpleNamespace(models=_FakeModels()))
    gemini = GeminiLLMClient(
        Settings(_env_file=None, gemini_api_key="AIza-fake"),
        sdk_client=sdk_client,
    )

    async def _run() -> None:
        async with AgentHarness(
            settings=_offline_settings(),
            tool_registry=build_demo_registry(),
            llm_client=gemini,
            db_path=":memory:",
        ) as harness:
            res = await harness.run_objective("Compute 1+2 and 3*4")
            assert res.state.status == AgentRunStatus.COMPLETED
            assert [r.output for r in res.state.tool_results] == [3.0, 12.0]

    asyncio.run(_run())
    second_turn_contents = calls[1]["contents"]
    assert second_turn_contents[1].parts[0].thought_signature == sig
    assert second_turn_contents[2].parts[0].function_response.id == "fc_a"
    assert second_turn_contents[2].parts[1].function_response.id == "fc_b"


def test_tool_failure_recovery_returns_error_observation_to_model() -> None:
    """Tool errors become structured observations so the model can recover."""
    fake_llm = FakeLLMClient(
        [
            LLMResponse(
                tool_calls=[ToolCall(id="bad_div", name="divide", arguments={"a": 10, "b": 0})],
                finish_reason=LLMFinishReason.TOOL_CALLS,
                model="gemini-3.8-flash",
            ),
            LLMResponse(
                tool_calls=[ToolCall(id="good_div", name="divide", arguments={"a": 10, "b": 2})],
                finish_reason=LLMFinishReason.TOOL_CALLS,
                model="gemini-3.8-flash",
            ),
            LLMResponse(
                text="Recovered: 10 / 2 = 5.0",
                tool_calls=[],
                finish_reason=LLMFinishReason.STOP,
                model="gemini-3.8-flash",
            ),
        ]
    )

    async def _run() -> None:
        async with AgentHarness(
            settings=_offline_settings(),
            tool_registry=build_demo_registry(),
            llm_client=fake_llm,
            db_path=":memory:",
        ) as harness:
            res = await harness.run_objective("Divide 10 by 2")
            assert res.state.status == AgentRunStatus.COMPLETED
            assert res.state.tool_results[0].success is False
            assert res.state.tool_results[1].success is True
            assert res.state.tool_results[1].output == 5.0
            # Verify the error observation was sent back to the LLM on step 2
            second_call_msgs = fake_llm.received_calls[1].messages
            assert second_call_msgs[-1].tool_results[0].success is False

    asyncio.run(_run())


def test_guardrails_max_steps_token_budget_and_loop_detection() -> None:
    """Enforces max_steps, max_total_tokens, and consecutive repeated tool-call detection."""
    # 1. Max steps
    step_llm = FakeLLMClient(
        [
            LLMResponse(
                tool_calls=[ToolCall(id=f"c{i}", name="add", arguments={"a": i, "b": 1})],
                finish_reason=LLMFinishReason.TOOL_CALLS,
                model="gemini-3.8-flash",
            )
            for i in range(5)
        ]
    )
    async def _run_max_steps() -> AgentRunStatus:
        async with AgentHarness(
            settings=_offline_settings(),
            tool_registry=build_demo_registry(),
            llm_client=step_llm,
            db_path=":memory:",
        ) as h:
            res = await h.run_objective("Loop", config=AgentConfig(max_steps=2))
            return res.state.status

    assert asyncio.run(_run_max_steps()) == AgentRunStatus.MAX_STEPS_REACHED

    # 2. Token budget
    tok_llm = FakeLLMClient(
        [
            LLMResponse(
                tool_calls=[ToolCall(id="c1", name="add", arguments={"a": 1, "b": 2})],
                finish_reason=LLMFinishReason.TOOL_CALLS,
                model="gemini-3.8-flash",
                usage=TokenUsage(total_tokens=150),
            ),
            LLMResponse(text="Should not reach", model="gemini-3.8-flash"),
        ]
    )
    async def _run_tok_budget() -> AgentRunStatus:
        async with AgentHarness(
            settings=_offline_settings(),
            tool_registry=build_demo_registry(),
            llm_client=tok_llm,
            db_path=":memory:",
        ) as h:
            res = await h.run_objective("Tokens", config=AgentConfig(max_total_tokens=100))
            return res.state.status

    assert asyncio.run(_run_tok_budget()) == AgentRunStatus.TOKEN_BUDGET_EXCEEDED

    # 3. Repeated tool-call loop detection
    loop_llm = FakeLLMClient(
        [
            LLMResponse(
                tool_calls=[ToolCall(id=f"rep{i}", name="add", arguments={"a": 1, "b": 1})],
                finish_reason=LLMFinishReason.TOOL_CALLS,
                model="gemini-3.8-flash",
            )
            for i in range(4)
        ]
    )
    async def _run_loop() -> AgentRunStatus:
        async with AgentHarness(
            settings=_offline_settings(),
            tool_registry=build_demo_registry(),
            llm_client=loop_llm,
            db_path=":memory:",
        ) as h:
            res = await h.run_objective("Repeat", config=AgentConfig(max_repeated_tool_calls=3))
            return res.state.status

    assert asyncio.run(_run_loop()) == AgentRunStatus.LOOP_DETECTED


def test_cancellation_and_llm_error_termination() -> None:
    """Supports cancel_event cancellation and handles LLM errors with FAILED status."""
    cancel_event = asyncio.Event()
    cancel_event.set()

    async def _run_cancel() -> AgentRunStatus:
        async with AgentHarness(
            settings=_offline_settings(),
            tool_registry=build_demo_registry(),
            llm_client=FakeLLMClient([]),
            db_path=":memory:",
        ) as h:
            res = await h.run_objective("Cancelled", cancel_event=cancel_event)
            return res.state.status

    assert asyncio.run(_run_cancel()) == AgentRunStatus.CANCELLED

    err_llm = FakeLLMClient([LLMAuthenticationError("Bad API key")])
    async def _run_err() -> tuple[AgentRunStatus, str | None]:
        async with AgentHarness(
            settings=_offline_settings(),
            tool_registry=build_demo_registry(),
            llm_client=err_llm,
            db_path=":memory:",
        ) as h:
            res = await h.run_objective("Fail")
            return res.state.status, res.state.error

    status, err = asyncio.run(_run_err())
    assert status == AgentRunStatus.FAILED
    assert "Bad API key" in (err or "")
