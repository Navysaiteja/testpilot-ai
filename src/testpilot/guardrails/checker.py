"""Runtime guardrails: step limits, deadlines, token budgets, cancellation, and loop detection."""

import asyncio
from dataclasses import dataclass
import json
import time

from testpilot.models import AgentRunState, AgentRunStatus, ToolCall, ToolExecutionResult


@dataclass(frozen=True, slots=True)
class GuardrailViolation:
    """Represents a triggered runtime boundary that halts the agent loop."""

    status: AgentRunStatus
    reason: str


def check_run_guardrails(
    state: AgentRunState,
    *,
    start_monotonic: float,
    cancel_event: asyncio.Event | None = None,
) -> GuardrailViolation | None:
    """Check cancellation, deadline, token budget, and step limits before a step."""
    if cancel_event is not None and cancel_event.is_set():
        return GuardrailViolation(
            status=AgentRunStatus.CANCELLED,
            reason="Run cancelled by caller.",
        )

    elapsed = time.monotonic() - start_monotonic
    if elapsed >= state.config.timeout_seconds:
        return GuardrailViolation(
            status=AgentRunStatus.TIMED_OUT,
            reason=f"Execution deadline exceeded ({state.config.timeout_seconds}s).",
        )

    if (
        state.config.max_total_tokens is not None
        and state.total_tokens_used >= state.config.max_total_tokens
    ):
        return GuardrailViolation(
            status=AgentRunStatus.TOKEN_BUDGET_EXCEEDED,
            reason=(
                f"Token budget exceeded ({state.total_tokens_used} >= "
                f"{state.config.max_total_tokens})."
            ),
        )

    if (
        state.config.max_tool_calls is not None
        and len(state.tool_calls) >= state.config.max_tool_calls
    ):
        return GuardrailViolation(
            status=AgentRunStatus.TOOL_BUDGET_EXCEEDED,
            reason=(
                f"Tool call budget exceeded ({len(state.tool_calls)} >= "
                f"{state.config.max_tool_calls})."
            ),
        )

    if state.current_step >= state.config.max_steps:
        return GuardrailViolation(
            status=AgentRunStatus.MAX_STEPS_REACHED,
            reason=f"Maximum execution steps reached ({state.config.max_steps}).",
        )

    return None


class RepeatedToolCallDetector:
    """Detects consecutive identical `(tool_name, arguments)` requests."""

    def __init__(self, max_repeats: int = 3) -> None:
        if max_repeats < 1:
            raise ValueError("max_repeats must be at least 1.")
        self._max_repeats = max_repeats
        self._last_signature: str | None = None
        self._consecutive_count: int = 0

    def record(self, tool_call: ToolCall) -> GuardrailViolation | None:
        """Record a tool call and return a violation if repeated consecutively."""
        signature = json.dumps(
            {"name": tool_call.name, "arguments": tool_call.arguments},
            sort_keys=True,
            default=str,
        )
        if signature == self._last_signature:
            self._consecutive_count += 1
        else:
            self._last_signature = signature
            self._consecutive_count = 1

        if self._consecutive_count >= self._max_repeats:
            return GuardrailViolation(
                status=AgentRunStatus.LOOP_DETECTED,
                reason=(
                    f"Repeated identical tool call '{tool_call.name}' "
                    f"{self._consecutive_count} times consecutively."
                ),
            )
        return None


class RepeatedFailureDetector:
    """Detects consecutive tool execution failures across steps."""

    def __init__(self, max_consecutive_failures: int = 5) -> None:
        if max_consecutive_failures < 1:
            raise ValueError("max_consecutive_failures must be at least 1.")
        self._max_consecutive_failures = max_consecutive_failures
        self._consecutive_failures = 0

    def record(self, result: ToolExecutionResult) -> GuardrailViolation | None:
        """Record a tool execution outcome and return a violation on repeated failures."""
        if result.success:
            self._consecutive_failures = 0
            return None

        self._consecutive_failures += 1
        if self._consecutive_failures >= self._max_consecutive_failures:
            return GuardrailViolation(
                status=AgentRunStatus.LOOP_DETECTED,
                reason=(
                    f"Consecutive tool failures reached limit ({self._consecutive_failures} "
                    f"failures in a row; last tool='{result.tool_name}')."
                ),
            )
        return None
