"""Safe, schema-validated tool executor with permission and timeout enforcement."""

import asyncio
import json
import time
from typing import Any

from pydantic import BaseModel, ValidationError

from testpilot.guardrails.sanitization import redact_secrets
from testpilot.models import (
    ToolCall,
    ToolErrorCode,
    ToolExecutionResult,
    ToolExecutionStatus,
)
from testpilot.tools.definition import ToolDefinition, ToolSideEffect
from testpilot.tools.permissions import ExecutionPolicy, evaluate_permission
from testpilot.tools.registry import ToolRegistry


def _elapsed_ms(start_time: float) -> float:
    """Compute elapsed milliseconds since `start_time`."""
    return round((time.perf_counter() - start_time) * 1000.0, 3)


def _format_validation_error(exc: ValidationError) -> str:
    """Format Pydantic validation errors into a concise, LLM-safe message."""
    parts: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(segment) for segment in err.get("loc", ())) or "arguments"
        msg = err.get("msg", "invalid value")
        parts.append(f"{loc}: {msg}")
    return "; ".join(parts) if parts else "Invalid tool arguments."


def _validate_arguments(
    schema: type[BaseModel],
    raw_arguments: dict[str, Any],
) -> dict[str, Any]:
    """Validate `raw_arguments` against `schema` and reject unexpected keys."""
    accepted_keys = set(schema.model_fields.keys()) | {
        field.alias for field in schema.model_fields.values() if field.alias
    }
    unexpected_keys = sorted(set(raw_arguments.keys()) - accepted_keys)
    if unexpected_keys:
        joined = ", ".join(unexpected_keys)
        raise ValueError(f"Unexpected argument(s): {joined}")

    validated = schema.model_validate(raw_arguments)
    return {field_name: getattr(validated, field_name) for field_name in schema.model_fields}


def _ensure_json_serializable(output: Any) -> None:
    """Verify that tool output can be serialized to standard JSON."""
    json.dumps(output, allow_nan=False)


class ToolExecutor:
    """Executes registered tools from structured `ToolCall` requests.

    Only explicitly registered tools in `ToolRegistry` can be invoked. No
    dynamic imports, `eval`, or `exec` are ever used.
    """

    def __init__(
        self,
        registry: ToolRegistry,
        policy: ExecutionPolicy | None = None,
    ) -> None:
        self._registry = registry
        self._policy = policy or ExecutionPolicy()

    async def execute(
        self,
        tool_call: ToolCall,
        *,
        approved_call_ids: set[str] | None = None,
        approved_tools: set[str] | None = None,
        policy_override: ExecutionPolicy | None = None,
    ) -> ToolExecutionResult:
        """Validate, authorize, and execute a single `ToolCall`."""
        start_time = time.perf_counter()
        active_policy = policy_override or self._policy

        tool = self._registry.get(tool_call.name)
        if tool is None:
            return ToolExecutionResult(
                tool_call_id=tool_call.id,
                tool_name=tool_call.name,
                status=ToolExecutionStatus.ERROR,
                success=False,
                error=f"Tool '{tool_call.name}' is not registered.",
                error_code=ToolErrorCode.TOOL_NOT_FOUND,
                retryable=False,
                duration_ms=_elapsed_ms(start_time),
            )

        try:
            kwargs = _validate_arguments(tool.input_schema, tool_call.arguments)
        except ValidationError as exc:
            return ToolExecutionResult(
                tool_call_id=tool_call.id,
                tool_name=tool.name,
                status=ToolExecutionStatus.ERROR,
                success=False,
                error=f"Invalid arguments: {_format_validation_error(exc)}",
                error_code=ToolErrorCode.INVALID_ARGUMENTS,
                retryable=False,
                duration_ms=_elapsed_ms(start_time),
            )
        except ValueError as exc:
            return ToolExecutionResult(
                tool_call_id=tool_call.id,
                tool_name=tool.name,
                status=ToolExecutionStatus.ERROR,
                success=False,
                error=f"Invalid arguments: {exc}",
                error_code=ToolErrorCode.INVALID_ARGUMENTS,
                retryable=False,
                duration_ms=_elapsed_ms(start_time),
            )

        decision = evaluate_permission(
            tool,
            tool_call,
            active_policy,
            approved_call_ids=approved_call_ids,
            approved_tools=approved_tools,
        )
        if not decision.allowed:
            return ToolExecutionResult(
                tool_call_id=tool_call.id,
                tool_name=tool.name,
                status=ToolExecutionStatus.DENIED,
                success=False,
                error=decision.reason or "Tool execution denied by policy.",
                error_code=decision.error_code or ToolErrorCode.PERMISSION_DENIED,
                retryable=False,
                duration_ms=_elapsed_ms(start_time),
            )

        return await self._invoke_tool(tool, tool_call, kwargs, start_time)

    async def _invoke_tool(
        self,
        tool: ToolDefinition,
        tool_call: ToolCall,
        kwargs: dict[str, Any],
        start_time: float,
    ) -> ToolExecutionResult:
        """Invoke the tool callable under its configured timeout."""
        try:
            if tool.is_async:
                output = await asyncio.wait_for(
                    tool.func(**kwargs),
                    timeout=tool.timeout_seconds,
                )
            else:
                # NOTE: asyncio.wait_for stops awaiting the worker thread on timeout,
                # but Python cannot forcibly kill a running thread in the background.
                output = await asyncio.wait_for(
                    asyncio.to_thread(tool.func, **kwargs),
                    timeout=tool.timeout_seconds,
                )
        except TimeoutError:
            return ToolExecutionResult(
                tool_call_id=tool_call.id,
                tool_name=tool.name,
                status=ToolExecutionStatus.TIMEOUT,
                success=False,
                error=f"Tool '{tool.name}' timed out after {tool.timeout_seconds}s.",
                error_code=ToolErrorCode.TOOL_TIMEOUT,
                retryable=(tool.side_effect == ToolSideEffect.READ_ONLY),
                duration_ms=_elapsed_ms(start_time),
            )
        except Exception as exc:
            return ToolExecutionResult(
                tool_call_id=tool_call.id,
                tool_name=tool.name,
                status=ToolExecutionStatus.ERROR,
                success=False,
                error=redact_secrets(f"{type(exc).__name__}: {exc}"),
                error_code=ToolErrorCode.TOOL_EXECUTION_ERROR,
                retryable=False,
                duration_ms=_elapsed_ms(start_time),
            )

        try:
            _ensure_json_serializable(output)
        except (TypeError, ValueError) as exc:
            return ToolExecutionResult(
                tool_call_id=tool_call.id,
                tool_name=tool.name,
                status=ToolExecutionStatus.ERROR,
                success=False,
                error=f"Tool output is not JSON-serializable: {exc}",
                error_code=ToolErrorCode.INVALID_TOOL_OUTPUT,
                retryable=False,
                duration_ms=_elapsed_ms(start_time),
            )

        return ToolExecutionResult(
            tool_call_id=tool_call.id,
            tool_name=tool.name,
            status=ToolExecutionStatus.SUCCESS,
            success=True,
            output=output,
            duration_ms=_elapsed_ms(start_time),
        )
