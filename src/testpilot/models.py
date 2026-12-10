"""Foundational data models for TestPilot AI agent runs and tool execution."""

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field, HttpUrl, model_validator


def _utc_now() -> datetime:
    """Return the current UTC timestamp."""
    return datetime.now(timezone.utc)


class AgentRunStatus(str, Enum):
    """Lifecycle status of an agent execution run."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"
    MAX_STEPS_REACHED = "max_steps_reached"
    TOKEN_BUDGET_EXCEEDED = "token_budget_exceeded"
    TOOL_BUDGET_EXCEEDED = "tool_budget_exceeded"
    LOOP_DETECTED = "loop_detected"


class ToolExecutionStatus(str, Enum):
    """Execution outcome status for a single tool invocation."""

    SUCCESS = "success"
    ERROR = "error"
    DENIED = "denied"
    TIMEOUT = "timeout"


class ToolErrorCode(str, Enum):
    """Standardized error categories for failed or rejected tool executions."""

    TOOL_NOT_FOUND = "TOOL_NOT_FOUND"
    INVALID_ARGUMENTS = "INVALID_ARGUMENTS"
    PERMISSION_DENIED = "PERMISSION_DENIED"
    APPROVAL_REQUIRED = "APPROVAL_REQUIRED"
    TOOL_TIMEOUT = "TOOL_TIMEOUT"
    TOOL_EXECUTION_ERROR = "TOOL_EXECUTION_ERROR"
    INVALID_TOOL_OUTPUT = "INVALID_TOOL_OUTPUT"


class AgentConfig(BaseModel):
    """Execution parameters governing a single agent run."""

    model: str = Field(default="gemini-3.8-flash", min_length=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_steps: int = Field(default=25, ge=1, le=200)
    max_tool_calls: int | None = Field(default=None, ge=1)
    timeout_seconds: int = Field(default=300, ge=1)
    max_total_tokens: int | None = Field(default=None, ge=1)
    max_repeated_tool_calls: int = Field(default=3, ge=1)
    max_consecutive_tool_failures: int = Field(default=5, ge=1)
    allowed_domains: list[str] = Field(default_factory=list)


class ToolCall(BaseModel):
    """Structured tool invocation requested by the LLM."""

    id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    provider_call_id: str | None = None


class MessageRole(str, Enum):
    """Provider-independent role for conversation messages."""

    SYSTEM = "system"
    USER = "user"
    MODEL = "model"
    TOOL = "tool"


class LLMFinishReason(str, Enum):
    """Normalized termination reason for an LLM generation response."""

    STOP = "stop"
    TOOL_CALLS = "tool_calls"
    MAX_TOKENS = "max_tokens"
    SAFETY = "safety"
    EMPTY = "empty"
    OTHER = "other"


class TokenUsage(BaseModel):
    """Token accounting reported by the LLM provider.

    Unavailable counts remain `None` rather than being fabricated.
    """

    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    thinking_tokens: int | None = Field(default=None, ge=0)
    cached_tokens: int | None = Field(default=None, ge=0)


class LLMMessage(BaseModel):
    """Provider-independent conversation message."""

    role: MessageRole
    text: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_results: list["ToolExecutionResult"] = Field(default_factory=list)
    provider_content: Any = None


class LLMResponse(BaseModel):
    """Normalized LLM generation outcome across providers."""

    text: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    finish_reason: LLMFinishReason = LLMFinishReason.STOP
    model: str
    usage: TokenUsage = Field(default_factory=TokenUsage)
    duration_ms: float | None = Field(default=None, ge=0.0)
    retry_count: int = Field(default=0, ge=0)
    provider_response_id: str | None = None
    provider_metadata: dict[str, Any] = Field(default_factory=dict)
    raw_model_content: Any = None


class ToolExecutionResult(BaseModel):
    """Normalized outcome produced by executing a tool call."""

    tool_call_id: str = Field(..., min_length=1)
    tool_name: str = Field(..., min_length=1)
    status: ToolExecutionStatus | None = None
    success: bool
    output: Any = None
    error: str | None = None
    error_code: ToolErrorCode | None = None
    retryable: bool = False
    duration_ms: float | None = Field(default=None, ge=0.0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _default_status(self) -> "ToolExecutionResult":
        """Default status from success when not explicitly provided."""
        if self.status is None:
            self.status = (
                ToolExecutionStatus.SUCCESS if self.success else ToolExecutionStatus.ERROR
            )
        return self


class AgentRunState(BaseModel):
    """Complete mutable state snapshot for an agent QA run."""

    run_id: str = Field(default_factory=lambda: uuid4().hex)
    visitor_id: str | None = None
    objective: str = Field(..., min_length=1)
    target_url: HttpUrl | None = None
    status: AgentRunStatus = AgentRunStatus.PENDING
    config: AgentConfig = Field(default_factory=AgentConfig)
    current_step: int = Field(default=0, ge=0)
    total_tokens_used: int = Field(default=0, ge=0)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_results: list[ToolExecutionResult] = Field(default_factory=list)
    summary: str | None = None
    error: str | None = None
    created_at: datetime = Field(default_factory=_utc_now)
    updated_at: datetime = Field(default_factory=_utc_now)


class AgentEventType(str, Enum):
    """Structured lifecycle and execution event types emitted by the orchestrator."""

    RUN_STARTED = "run_started"
    STEP_STARTED = "step_started"
    LLM_REQUESTED = "llm_requested"
    LLM_RESPONDED = "llm_responded"
    LLM_RETRIED = "llm_retried"
    TOOL_CALL_STARTED = "tool_call_started"
    TOOL_CALL_COMPLETED = "tool_call_completed"
    VALIDATION_FAILED = "validation_failed"
    STATE_PERSISTED = "state_persisted"
    GUARDRAIL_TRIGGERED = "guardrail_triggered"
    RUN_FINISHED = "run_finished"
    RUN_FAILED = "run_failed"
    RUN_CANCELLED = "run_cancelled"


class AgentEvent(BaseModel):
    """Structured execution event for observability and debugging."""

    run_id: str
    sequence: int = Field(default=0, ge=0)
    step: int = Field(default=0, ge=0)
    event_type: AgentEventType
    timestamp: datetime = Field(default_factory=_utc_now)
    message: str = ""
    data: dict[str, Any] = Field(default_factory=dict)


class RunMetrics(BaseModel):
    """Aggregated execution metrics computed from a run's state and trace events."""

    run_id: str
    status: AgentRunStatus
    steps_executed: int = Field(default=0, ge=0)
    total_duration_ms: float | None = Field(default=None, ge=0.0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    llm_requests: int = Field(default=0, ge=0)
    llm_retries: int = Field(default=0, ge=0)
    tool_calls_total: int = Field(default=0, ge=0)
    tool_calls_succeeded: int = Field(default=0, ge=0)
    tool_calls_failed: int = Field(default=0, ge=0)
    tool_success_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    validation_errors: int = Field(default=0, ge=0)
    guardrail_violations: int = Field(default=0, ge=0)
    error_counts_by_code: dict[str, int] = Field(default_factory=dict)
