"""Minimal extensible permission policy for tool execution."""

from dataclasses import dataclass

from pydantic import BaseModel, Field

from testpilot.models import ToolCall, ToolErrorCode
from testpilot.tools.definition import ToolDefinition, ToolSideEffect


class ExecutionPolicy(BaseModel):
    """Runtime policy governing which tools may execute.

    By default, state-changing tools are denied unless explicitly enabled.
    """

    allow_state_changing: bool = False
    allowed_tools: set[str] | None = None
    denied_tools: set[str] = Field(default_factory=set)


@dataclass(frozen=True, slots=True)
class PermissionDecision:
    """Outcome of evaluating a tool call against an ExecutionPolicy."""

    allowed: bool
    error_code: ToolErrorCode | None = None
    reason: str | None = None


def evaluate_permission(
    tool: ToolDefinition,
    tool_call: ToolCall,
    policy: ExecutionPolicy,
    *,
    approved_call_ids: set[str] | None = None,
    approved_tools: set[str] | None = None,
) -> PermissionDecision:
    """Evaluate whether `tool_call` is permitted under `policy`.

    Approvals must be supplied out-of-band by the runtime/caller via
    `approved_call_ids` or `approved_tools`—never via `tool_call.arguments`.
    """
    if tool.name in policy.denied_tools:
        return PermissionDecision(
            allowed=False,
            error_code=ToolErrorCode.PERMISSION_DENIED,
            reason=f"Tool '{tool.name}' is explicitly denied by execution policy.",
        )

    if policy.allowed_tools is not None and tool.name not in policy.allowed_tools:
        return PermissionDecision(
            allowed=False,
            error_code=ToolErrorCode.PERMISSION_DENIED,
            reason=f"Tool '{tool.name}' is not in the execution policy allowlist.",
        )

    if tool.side_effect == ToolSideEffect.STATE_CHANGING and not policy.allow_state_changing:
        return PermissionDecision(
            allowed=False,
            error_code=ToolErrorCode.PERMISSION_DENIED,
            reason=(
                f"Tool '{tool.name}' is state-changing and disallowed by the current policy."
            ),
        )

    if tool.requires_approval:
        call_approved = bool(approved_call_ids and tool_call.id in approved_call_ids)
        tool_approved = bool(approved_tools and tool.name in approved_tools)
        if not (call_approved or tool_approved):
            return PermissionDecision(
                allowed=False,
                error_code=ToolErrorCode.APPROVAL_REQUIRED,
                reason=f"Tool '{tool.name}' requires explicit human approval before execution.",
            )

    return PermissionDecision(allowed=True)
