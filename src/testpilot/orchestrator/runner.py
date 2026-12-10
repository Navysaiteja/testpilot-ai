"""Orchestrator: coordinates the step-by-step agent execution loop."""

import asyncio
from datetime import datetime, timezone
import time

from testpilot.context import ContextManager
from testpilot.guardrails import (
    RepeatedFailureDetector,
    RepeatedToolCallDetector,
    check_run_guardrails,
    redact_secrets,
)
from testpilot.llm import LLMClient, LLMError
from testpilot.memory import MemoryManager
from testpilot.models import (
    AgentEventType,
    AgentRunState,
    AgentRunStatus,
    LLMFinishReason,
    ToolErrorCode,
    ToolExecutionResult,
)
from testpilot.observability import EventCollector
from testpilot.persistence import SQLiteRunStore
from testpilot.tools import ToolExecutor, ToolRegistry


def _touch(state: AgentRunState) -> None:
    state.updated_at = datetime.now(timezone.utc)


def _reported_step_tokens(usage_total: int | None, inp: int | None, out: int | None) -> int:
    if usage_total is not None:
        return usage_total
    return (inp or 0) + (out or 0)


class Orchestrator:
    """Coordinates the perceive-reason-act loop for a single `AgentRunState`.

    Depends only on provider-independent interfaces (`LLMClient`, `ToolRegistry`,
    `ToolExecutor`, `MemoryManager`, `ContextManager`, `SQLiteRunStore`,
    `EventCollector`).
    """

    def __init__(
        self,
        *,
        llm_client: LLMClient,
        tool_registry: ToolRegistry,
        tool_executor: ToolExecutor,
        memory: MemoryManager,
        context_manager: ContextManager,
        run_store: SQLiteRunStore | None = None,
        event_collector: EventCollector | None = None,
    ) -> None:
        self._llm = llm_client
        self._registry = tool_registry
        self._executor = tool_executor
        self._memory = memory
        self._context = context_manager
        self._run_store = run_store
        self._events = event_collector or EventCollector()

    def _persist(self, state: AgentRunState) -> None:
        _touch(state)
        if self._run_store is not None:
            self._run_store.save(state)
            self._events.emit(
                state.run_id,
                AgentEventType.STATE_PERSISTED,
                step=state.current_step,
                message=f"Persisted state (status={state.status.value}).",
            )

    def _emit(
        self,
        run_id: str,
        event_type: AgentEventType,
        *,
        step: int = 0,
        message: str = "",
        data: dict | None = None,
    ) -> None:
        self._events.emit(run_id, event_type, step=step, message=message, data=data)

    async def run(
        self,
        state: AgentRunState,
        *,
        system_instruction: str | None = None,
        cancel_event: asyncio.Event | None = None,
        approved_call_ids: set[str] | None = None,
        approved_tools: set[str] | None = None,
    ) -> AgentRunState:
        """Execute the agent loop until completion, guardrail termination, or error."""
        start_monotonic = time.monotonic()
        repeat_detector = RepeatedToolCallDetector(
            max_repeats=state.config.max_repeated_tool_calls
        )
        failure_detector = RepeatedFailureDetector(
            max_consecutive_failures=state.config.max_consecutive_tool_failures
        )

        state.status = AgentRunStatus.RUNNING
        self._emit(
            state.run_id,
            AgentEventType.RUN_STARTED,
            message=f"Started run for objective: {state.objective}",
        )
        if self._memory.count_messages(state.run_id) == 0:
            self._memory.add_user_message(state.run_id, state.objective)
        self._persist(state)

        try:
            while True:
                violation = check_run_guardrails(
                    state,
                    start_monotonic=start_monotonic,
                    cancel_event=cancel_event,
                )
                if violation is not None:
                    state.status = violation.status
                    state.error = violation.reason
                    event_type = (
                        AgentEventType.RUN_CANCELLED
                        if violation.status == AgentRunStatus.CANCELLED
                        else AgentEventType.GUARDRAIL_TRIGGERED
                    )
                    self._emit(
                        state.run_id,
                        event_type,
                        step=state.current_step,
                        message=violation.reason,
                        data={
                            "status": violation.status.value,
                            "total_duration_ms": round((time.monotonic() - start_monotonic) * 1000.0, 3),
                        },
                    )
                    self._persist(state)
                    return state

                state.current_step += 1
                self._emit(
                    state.run_id,
                    AgentEventType.STEP_STARTED,
                    step=state.current_step,
                    message=f"Starting step {state.current_step}.",
                )

                history = self._memory.get_history(state.run_id)
                tools = self._registry.list_tools()
                window = self._context.build_context(
                    history,
                    system_instruction=system_instruction,
                    tools=tools,
                )

                self._emit(
                    state.run_id,
                    AgentEventType.LLM_REQUESTED,
                    step=state.current_step,
                    data={
                        "included_messages": window.included_messages,
                        "compacted_messages": window.compacted_messages,
                        "estimated_tokens": window.estimated_tokens,
                    },
                )
                response = await self._llm.generate(
                    messages=window.messages,
                    tools=tools,
                    system_instruction=window.system_instruction,
                    temperature=state.config.temperature,
                )

                step_tokens = _reported_step_tokens(
                    response.usage.total_tokens,
                    response.usage.input_tokens,
                    response.usage.output_tokens,
                )
                state.total_tokens_used += step_tokens
                if response.retry_count > 0:
                    self._emit(
                        state.run_id,
                        AgentEventType.LLM_RETRIED,
                        step=state.current_step,
                        message=f"LLM call succeeded after {response.retry_count} retry attempt(s).",
                        data={"retry_count": response.retry_count, "model": response.model},
                    )
                self._emit(
                    state.run_id,
                    AgentEventType.LLM_RESPONDED,
                    step=state.current_step,
                    data={
                        "model": response.model,
                        "finish_reason": response.finish_reason.value,
                        "tool_call_count": len(response.tool_calls),
                        "input_tokens": response.usage.input_tokens,
                        "output_tokens": response.usage.output_tokens,
                        "step_tokens": step_tokens,
                        "total_tokens_used": state.total_tokens_used,
                        "duration_ms": response.duration_ms,
                        "retry_count": response.retry_count,
                    },
                )

                self._memory.add_model_response(state.run_id, response)

                if not response.tool_calls:
                    total_dur = round((time.monotonic() - start_monotonic) * 1000.0, 3)
                    if response.finish_reason == LLMFinishReason.SAFETY:
                        state.status = AgentRunStatus.FAILED
                        state.error = "Model response blocked by safety policy."
                        self._emit(
                            state.run_id,
                            AgentEventType.RUN_FAILED,
                            step=state.current_step,
                            message=state.error,
                            data={"total_duration_ms": total_dur},
                        )
                    else:
                        state.status = AgentRunStatus.COMPLETED
                        state.summary = response.text
                        self._emit(
                            state.run_id,
                            AgentEventType.RUN_FINISHED,
                            step=state.current_step,
                            message="Run completed successfully.",
                            data={"total_duration_ms": total_dur},
                        )
                    self._persist(state)
                    return state

                # Check repeated identical tool calls before executing
                for call in response.tool_calls:
                    repeat_violation = repeat_detector.record(call)
                    if repeat_violation is not None:
                        state.status = repeat_violation.status
                        state.error = repeat_violation.reason
                        self._emit(
                            state.run_id,
                            AgentEventType.GUARDRAIL_TRIGGERED,
                            step=state.current_step,
                            message=repeat_violation.reason,
                            data={"status": repeat_violation.status.value},
                        )
                        self._persist(state)
                        return state

                step_results: list[ToolExecutionResult] = []
                for call in response.tool_calls:
                    if cancel_event is not None and cancel_event.is_set():
                        if step_results:
                            self._memory.add_tool_results(state.run_id, step_results)
                        state.status = AgentRunStatus.CANCELLED
                        state.error = "Run cancelled during tool execution."
                        self._emit(
                            state.run_id,
                            AgentEventType.RUN_CANCELLED,
                            step=state.current_step,
                            message=state.error,
                        )
                        self._persist(state)
                        return state

                    self._emit(
                        state.run_id,
                        AgentEventType.TOOL_CALL_STARTED,
                        step=state.current_step,
                        data={"tool_name": call.name, "tool_call_id": call.id},
                    )
                    result = await self._executor.execute(
                        call,
                        approved_call_ids=approved_call_ids,
                        approved_tools=approved_tools,
                    )
                    if call.provider_call_id:
                        result = result.model_copy(
                            update={
                                "metadata": {
                                    **result.metadata,
                                    "provider_call_id": call.provider_call_id,
                                }
                            }
                        )
                    self._emit(
                        state.run_id,
                        AgentEventType.TOOL_CALL_COMPLETED,
                        step=state.current_step,
                        data={
                            "tool_name": result.tool_name,
                            "tool_call_id": result.tool_call_id,
                            "status": result.status.value if result.status else None,
                            "success": result.success,
                            "duration_ms": result.duration_ms,
                            "error_code": result.error_code.value if result.error_code else None,
                        },
                    )
                    if result.error_code == ToolErrorCode.INVALID_ARGUMENTS:
                        self._emit(
                            state.run_id,
                            AgentEventType.VALIDATION_FAILED,
                            step=state.current_step,
                            message=result.error or "Invalid tool arguments.",
                            data={
                                "tool_name": result.tool_name,
                                "tool_call_id": result.tool_call_id,
                            },
                        )
                    step_results.append(result)
                    state.tool_calls.append(call)
                    state.tool_results.append(result)

                    failure_violation = failure_detector.record(result)
                    if failure_violation is not None:
                        self._memory.add_tool_results(state.run_id, step_results)
                        state.status = failure_violation.status
                        state.error = failure_violation.reason
                        self._emit(
                            state.run_id,
                            AgentEventType.GUARDRAIL_TRIGGERED,
                            step=state.current_step,
                            message=failure_violation.reason,
                            data={"status": failure_violation.status.value},
                        )
                        self._persist(state)
                        return state

                # Store all tool observations (including errors) so the model can recover
                self._memory.add_tool_results(state.run_id, step_results)
                self._persist(state)

        except asyncio.CancelledError:
            state.status = AgentRunStatus.CANCELLED
            state.error = "Run cancelled by asyncio task cancellation."
            self._emit(
                state.run_id,
                AgentEventType.RUN_CANCELLED,
                step=state.current_step,
                message=state.error,
            )
            self._persist(state)
            raise
        except LLMError as exc:
            state.status = AgentRunStatus.FAILED
            state.error = redact_secrets(f"{exc.error_code}: {exc}")
            if not state.summary:
                state.summary = (
                    f"Partial run halted at step {state.current_step} ({exc.error_code}). "
                    "Any findings and evidence collected before termination are preserved."
                )
            self._emit(
                state.run_id,
                AgentEventType.RUN_FAILED,
                step=state.current_step,
                message=state.error,
            )
            self._persist(state)
            return state
        except Exception as exc:
            state.status = AgentRunStatus.FAILED
            state.error = redact_secrets(f"{type(exc).__name__}: {exc}")
            self._emit(
                state.run_id,
                AgentEventType.RUN_FAILED,
                step=state.current_step,
                message=state.error,
            )
            self._persist(state)
            return state
