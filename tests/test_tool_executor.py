"""Tests for ToolExecutor, validation, permissions, timeouts, and error handling."""

import asyncio
import time

from pydantic import BaseModel

from testpilot.models import (
    ToolCall,
    ToolErrorCode,
    ToolExecutionStatus,
)
from testpilot.tools import (
    ExecutionPolicy,
    ToolDefinition,
    ToolExecutor,
    ToolInputSchema,
    ToolRegistry,
    ToolSideEffect,
)
from testpilot.tools.demo_tools import build_demo_registry


class NoArgsInput(ToolInputSchema):
    """Empty input schema."""


class PlainBaseModelInput(BaseModel):
    """Plain BaseModel without explicit extra='forbid'."""

    value: int


def test_sync_tool_execution_success() -> None:
    """Synchronous tools execute cleanly and preserve call ID and duration."""
    executor = ToolExecutor(build_demo_registry())
    call = ToolCall(id="call_sync_1", name="add", arguments={"a": 3, "b": 4.5})

    result = asyncio.run(executor.execute(call))

    assert result.tool_call_id == "call_sync_1"
    assert result.tool_name == "add"
    assert result.status == ToolExecutionStatus.SUCCESS
    assert result.success is True
    assert result.output == 7.5
    assert result.error is None
    assert result.error_code is None
    assert result.duration_ms is not None and result.duration_ms >= 0.0


def test_async_tool_execution_success() -> None:
    """Asynchronous tools execute cleanly within timeout."""
    executor = ToolExecutor(build_demo_registry(async_timeout_seconds=0.5))
    call = ToolCall(
        id="call_async_1",
        name="async_wait",
        arguments={"delay_seconds": 0.01},
    )

    result = asyncio.run(executor.execute(call))

    assert result.tool_call_id == "call_async_1"
    assert result.status == ToolExecutionStatus.SUCCESS
    assert result.success is True
    assert result.output == {"slept_seconds": 0.01}


def test_unknown_tool_rejected() -> None:
    """Unknown tool names return TOOL_NOT_FOUND without crashing."""
    executor = ToolExecutor(build_demo_registry())
    call = ToolCall(id="call_unknown_1", name="nonexistent", arguments={})

    result = asyncio.run(executor.execute(call))

    assert result.tool_call_id == "call_unknown_1"
    assert result.status == ToolExecutionStatus.ERROR
    assert result.success is False
    assert result.error_code == ToolErrorCode.TOOL_NOT_FOUND
    assert result.retryable is False
    assert result.duration_ms is not None


def test_missing_and_invalid_arguments_rejected() -> None:
    """Missing or wrongly typed arguments return INVALID_ARGUMENTS."""
    executor = ToolExecutor(build_demo_registry())

    missing_call = ToolCall(id="call_missing", name="add", arguments={"a": 1})
    missing_res = asyncio.run(executor.execute(missing_call))
    assert missing_res.tool_call_id == "call_missing"
    assert missing_res.error_code == ToolErrorCode.INVALID_ARGUMENTS
    assert missing_res.success is False

    bad_type_call = ToolCall(id="call_bad_type", name="add", arguments={"a": "abc", "b": 2})
    bad_type_res = asyncio.run(executor.execute(bad_type_call))
    assert bad_type_res.tool_call_id == "call_bad_type"
    assert bad_type_res.error_code == ToolErrorCode.INVALID_ARGUMENTS
    assert bad_type_res.success is False


def test_unexpected_arguments_rejected_even_for_plain_basemodel() -> None:
    """Unexpected extra arguments are rejected regardless of BaseModel extra setting."""
    registry = ToolRegistry()
    registry.register(
        ToolDefinition(
            name="echo_val",
            description="Echo value.",
            input_schema=PlainBaseModelInput,
            func=lambda value: value,
        )
    )
    executor = ToolExecutor(registry)
    call = ToolCall(
        id="call_extra",
        name="echo_val",
        arguments={"value": 5, "approved": True},
    )

    result = asyncio.run(executor.execute(call))

    assert result.tool_call_id == "call_extra"
    assert result.success is False
    assert result.error_code == ToolErrorCode.INVALID_ARGUMENTS
    assert "Unexpected argument" in (result.error or "")


def test_division_by_zero_and_tool_exceptions_handled() -> None:
    """Exceptions inside tools become structured TOOL_EXECUTION_ERROR results."""
    executor = ToolExecutor(build_demo_registry())

    div_res = asyncio.run(
        executor.execute(ToolCall(id="call_div0", name="divide", arguments={"a": 5, "b": 0}))
    )
    assert div_res.tool_call_id == "call_div0"
    assert div_res.status == ToolExecutionStatus.ERROR
    assert div_res.success is False
    assert div_res.error_code == ToolErrorCode.TOOL_EXECUTION_ERROR
    assert "ZeroDivisionError" in (div_res.error or "")

    err_res = asyncio.run(
        executor.execute(
            ToolCall(id="call_boom", name="raise_error", arguments={"reason": "boom"})
        )
    )
    assert err_res.tool_call_id == "call_boom"
    assert err_res.error_code == ToolErrorCode.TOOL_EXECUTION_ERROR
    assert "RuntimeError: boom" in (err_res.error or "")
    # Ensure raw stack trace frames are not leaked
    assert "Traceback" not in (err_res.error or "")


def test_async_and_state_changing_timeout_handling() -> None:
    """Timeouts return TOOL_TIMEOUT; state-changing tools are never marked retryable."""
    registry = build_demo_registry(async_timeout_seconds=0.05)

    async def slow_state_change() -> str:
        await asyncio.sleep(0.2)
        return "done"

    registry.register(
        ToolDefinition(
            name="slow_mutation",
            description="Slow state change.",
            input_schema=NoArgsInput,
            func=slow_state_change,
            timeout_seconds=0.05,
            side_effect=ToolSideEffect.STATE_CHANGING,
        )
    )
    executor = ToolExecutor(
        registry,
        policy=ExecutionPolicy(allow_state_changing=True),
    )

    ro_res = asyncio.run(
        executor.execute(
            ToolCall(id="call_to_ro", name="async_wait", arguments={"delay_seconds": 0.2})
        )
    )
    assert ro_res.tool_call_id == "call_to_ro"
    assert ro_res.status == ToolExecutionStatus.TIMEOUT
    assert ro_res.error_code == ToolErrorCode.TOOL_TIMEOUT
    assert ro_res.retryable is True
    assert ro_res.duration_ms is not None and ro_res.duration_ms >= 40.0

    sc_res = asyncio.run(
        executor.execute(ToolCall(id="call_to_sc", name="slow_mutation", arguments={}))
    )
    assert sc_res.tool_call_id == "call_to_sc"
    assert sc_res.status == ToolExecutionStatus.TIMEOUT
    assert sc_res.error_code == ToolErrorCode.TOOL_TIMEOUT
    assert sc_res.retryable is False


def test_sync_tool_timeout_handling() -> None:
    """Synchronous tools exceeding timeout return TOOL_TIMEOUT cleanly."""
    registry = ToolRegistry()

    def slow_sync() -> str:
        time.sleep(0.2)
        return "finished"

    registry.register(
        ToolDefinition(
            name="slow_sync",
            description="Slow synchronous tool.",
            input_schema=NoArgsInput,
            func=slow_sync,
            timeout_seconds=0.05,
        )
    )
    executor = ToolExecutor(registry)

    result = asyncio.run(
        executor.execute(ToolCall(id="call_sync_to", name="slow_sync", arguments={}))
    )

    assert result.tool_call_id == "call_sync_to"
    assert result.status == ToolExecutionStatus.TIMEOUT
    assert result.error_code == ToolErrorCode.TOOL_TIMEOUT
    assert result.success is False


def test_permission_and_approval_enforcement() -> None:
    """Policy blocks state-changing tools by default and enforces human approval."""
    registry = build_demo_registry()
    default_executor = ToolExecutor(registry)

    call = ToolCall(
        id="call_ticket_1",
        name="create_ticket",
        arguments={"title": "Broken checkout", "severity": "high"},
    )

    # Default policy denies state-changing tools
    denied_res = asyncio.run(default_executor.execute(call))
    assert denied_res.tool_call_id == "call_ticket_1"
    assert denied_res.status == ToolExecutionStatus.DENIED
    assert denied_res.error_code == ToolErrorCode.PERMISSION_DENIED

    # Even with state-changing allowed, approval is still required
    state_executor = ToolExecutor(
        registry,
        policy=ExecutionPolicy(allow_state_changing=True),
    )
    unapproved_res = asyncio.run(state_executor.execute(call))
    assert unapproved_res.status == ToolExecutionStatus.DENIED
    assert unapproved_res.error_code == ToolErrorCode.APPROVAL_REQUIRED

    # Approved via out-of-band call ID succeeds
    approved_res = asyncio.run(
        state_executor.execute(call, approved_call_ids={"call_ticket_1"})
    )
    assert approved_res.status == ToolExecutionStatus.SUCCESS
    assert approved_res.success is True
    assert approved_res.output["ticket_id"] == "SIM-101"


def test_non_serializable_tool_output_rejected() -> None:
    """Tools returning non-JSON-serializable objects return INVALID_TOOL_OUTPUT."""
    registry = ToolRegistry()
    registry.register(
        ToolDefinition(
            name="bad_output",
            description="Returns an unserializable object.",
            input_schema=NoArgsInput,
            func=lambda: object(),
        )
    )
    executor = ToolExecutor(registry)

    result = asyncio.run(
        executor.execute(ToolCall(id="call_bad_out", name="bad_output", arguments={}))
    )

    assert result.tool_call_id == "call_bad_out"
    assert result.status == ToolExecutionStatus.ERROR
    assert result.success is False
    assert result.error_code == ToolErrorCode.INVALID_TOOL_OUTPUT
    assert result.output is None
