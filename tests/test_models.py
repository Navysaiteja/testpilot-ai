"""Tests for foundational agent data models."""

import pytest
from pydantic import ValidationError

from testpilot.models import (
    AgentConfig,
    AgentRunState,
    AgentRunStatus,
    ToolCall,
    ToolExecutionResult,
)


def test_agent_run_status_values() -> None:
    """AgentRunStatus enum exposes expected lifecycle states."""
    assert AgentRunStatus.PENDING.value == "pending"
    assert AgentRunStatus.RUNNING.value == "running"
    assert AgentRunStatus.COMPLETED.value == "completed"
    assert AgentRunStatus.FAILED.value == "failed"


def test_agent_config_defaults_and_validation() -> None:
    """AgentConfig applies defaults and enforces numeric constraints."""
    config = AgentConfig()
    assert config.model == "gemini-3.8-flash"
    assert config.max_steps == 25
    assert config.allowed_domains == []

    with pytest.raises(ValidationError):
        AgentConfig(max_steps=0)

    with pytest.raises(ValidationError):
        AgentConfig(temperature=-0.1)


def test_tool_call_and_execution_result() -> None:
    """ToolCall and ToolExecutionResult validate and store structured payloads."""
    call = ToolCall(
        id="call_123",
        name="navigate",
        arguments={"url": "https://example.com"},
    )
    result = ToolExecutionResult(
        tool_call_id=call.id,
        tool_name=call.name,
        success=True,
        output={"title": "Example Domain"},
        duration_ms=142.5,
    )

    assert call.arguments["url"] == "https://example.com"
    assert result.tool_call_id == "call_123"
    assert result.success is True
    assert result.error is None


def test_agent_run_state_creation_and_round_trip() -> None:
    """AgentRunState generates IDs/timestamps and serializes cleanly."""
    state = AgentRunState(
        objective="Verify login form validation",
        target_url="https://example.com/login",
    )

    assert len(state.run_id) == 32
    assert state.status == AgentRunStatus.PENDING
    assert state.current_step == 0
    assert state.created_at.tzinfo is not None

    payload = state.model_dump_json()
    restored = AgentRunState.model_validate_json(payload)
    assert restored.run_id == state.run_id
    assert str(restored.target_url) == "https://example.com/login"


def test_agent_run_state_rejects_empty_objective_or_bad_url() -> None:
    """AgentRunState rejects empty objectives and malformed target URLs."""
    with pytest.raises(ValidationError):
        AgentRunState(objective="")

    with pytest.raises(ValidationError):
        AgentRunState(objective="Check checkout", target_url="not-a-url")
