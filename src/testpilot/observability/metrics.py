"""Deterministic execution metrics computation from run state and trace events."""

from collections import Counter
from typing import Sequence

from testpilot.models import (
    AgentEvent,
    AgentEventType,
    AgentRunState,
    RunMetrics,
    ToolErrorCode,
)


def compute_run_metrics(
    state: AgentRunState,
    events: Sequence[AgentEvent],
) -> RunMetrics:
    """Compute execution duration, token usage, tool success rate, and error counts."""
    input_tokens = 0
    output_tokens = 0
    total_tokens = 0
    llm_requests = 0
    llm_retries = 0
    validation_errors = 0
    guardrail_violations = 0
    total_duration_ms: float | None = None

    for ev in events:
        if ev.event_type == AgentEventType.LLM_REQUESTED:
            llm_requests += 1
        elif ev.event_type == AgentEventType.LLM_RESPONDED:
            input_tokens += int(ev.data.get("input_tokens") or 0)
            output_tokens += int(ev.data.get("output_tokens") or 0)
            step_total = ev.data.get("step_tokens")
            if step_total is not None:
                total_tokens += int(step_total)
        elif ev.event_type == AgentEventType.LLM_RETRIED:
            llm_retries += int(ev.data.get("retry_count") or 1)
        elif ev.event_type == AgentEventType.VALIDATION_FAILED:
            validation_errors += 1
        elif ev.event_type == AgentEventType.GUARDRAIL_TRIGGERED:
            guardrail_violations += 1
            if "total_duration_ms" in ev.data and ev.data["total_duration_ms"] is not None:
                total_duration_ms = float(ev.data["total_duration_ms"])
        elif ev.event_type in (
            AgentEventType.RUN_FINISHED,
            AgentEventType.RUN_FAILED,
            AgentEventType.RUN_CANCELLED,
        ):
            if "total_duration_ms" in ev.data and ev.data["total_duration_ms"] is not None:
                total_duration_ms = float(ev.data["total_duration_ms"])

    if total_tokens == 0 and state.total_tokens_used > 0:
        total_tokens = state.total_tokens_used

    if total_duration_ms is None and state.updated_at >= state.created_at:
        total_duration_ms = round(
            (state.updated_at - state.created_at).total_seconds() * 1000.0, 3
        )

    tool_calls_total = len(state.tool_results)
    tool_calls_succeeded = sum(1 for r in state.tool_results if r.success)
    tool_calls_failed = tool_calls_total - tool_calls_succeeded
    tool_success_rate = (
        round(tool_calls_succeeded / tool_calls_total, 4) if tool_calls_total > 0 else 0.0
    )

    error_counter: Counter[str] = Counter()
    for res in state.tool_results:
        if not res.success:
            code = res.error_code.value if res.error_code else "UNKNOWN_ERROR"
            error_counter[code] += 1
            if res.error_code == ToolErrorCode.INVALID_ARGUMENTS and validation_errors == 0:
                pass  # validation_errors is counted from VALIDATION_FAILED events if emitted

    if validation_errors == 0:
        validation_errors = error_counter.get(ToolErrorCode.INVALID_ARGUMENTS.value, 0)

    return RunMetrics(
        run_id=state.run_id,
        status=state.status,
        steps_executed=state.current_step,
        total_duration_ms=total_duration_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        llm_requests=llm_requests,
        llm_retries=llm_retries,
        tool_calls_total=tool_calls_total,
        tool_calls_succeeded=tool_calls_succeeded,
        tool_calls_failed=tool_calls_failed,
        tool_success_rate=tool_success_rate,
        validation_errors=validation_errors,
        guardrail_violations=guardrail_violations,
        error_counts_by_code=dict(error_counter),
    )
