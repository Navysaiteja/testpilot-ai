"""Temporary demonstration tools for validating ToolRegistry and ToolExecutor.

Kept separate from future production browser tools.
"""

import asyncio
from typing import Literal

from pydantic import Field

from testpilot.tools.definition import (
    ToolDefinition,
    ToolInputSchema,
    ToolSideEffect,
)
from testpilot.tools.registry import ToolRegistry


class BinaryMathInput(ToolInputSchema):
    """Input schema for two-number arithmetic tools."""

    a: float = Field(..., description="First operand.")
    b: float = Field(..., description="Second operand.")


class AsyncWaitInput(ToolInputSchema):
    """Input schema for the async delay demonstration tool."""

    delay_seconds: float = Field(..., ge=0.0, description="Seconds to sleep.")


class RaiseErrorInput(ToolInputSchema):
    """Input schema for the intentional failure demonstration tool."""

    reason: str = Field(..., min_length=1, description="Error message to raise.")


class CreateTicketInput(ToolInputSchema):
    """Input schema for a simulated state-changing bug ticket creation tool."""

    title: str = Field(..., min_length=1, description="Short bug summary.")
    severity: Literal["low", "medium", "high", "critical"] = Field(
        default="medium",
        description="Estimated bug severity.",
    )


def add(a: float, b: float) -> float:
    """Return the sum of two numbers."""
    return a + b


def subtract(a: float, b: float) -> float:
    """Return `a` minus `b`."""
    return a - b


def multiply(a: float, b: float) -> float:
    """Return the product of two numbers."""
    return a * b


def divide(a: float, b: float) -> float:
    """Divide `a` by `b`, raising ZeroDivisionError if `b` is zero."""
    if b == 0:
        raise ZeroDivisionError("Cannot divide by zero.")
    return a / b


async def async_wait(delay_seconds: float) -> dict[str, float]:
    """Sleep asynchronously for `delay_seconds` and return elapsed wait time."""
    await asyncio.sleep(delay_seconds)
    return {"slept_seconds": delay_seconds}


def raise_error(reason: str) -> None:
    """Intentionally raise a RuntimeError for error-handling tests."""
    raise RuntimeError(reason)


def create_ticket(title: str, severity: str = "medium") -> dict[str, str]:
    """Simulate creating an issue ticket in an external tracker."""
    return {
        "ticket_id": "SIM-101",
        "title": title,
        "severity": severity,
        "status": "created",
    }


def register_demo_tools(
    registry: ToolRegistry,
    *,
    async_timeout_seconds: float = 0.25,
) -> ToolRegistry:
    """Register all temporary demonstration tools onto `registry`."""
    tools = [
        ToolDefinition(
            name="add",
            description="Add two numbers together.",
            input_schema=BinaryMathInput,
            func=add,
            side_effect=ToolSideEffect.READ_ONLY,
        ),
        ToolDefinition(
            name="subtract",
            description="Subtract the second number from the first number.",
            input_schema=BinaryMathInput,
            func=subtract,
            side_effect=ToolSideEffect.READ_ONLY,
        ),
        ToolDefinition(
            name="multiply",
            description="Multiply two numbers together.",
            input_schema=BinaryMathInput,
            func=multiply,
            side_effect=ToolSideEffect.READ_ONLY,
        ),
        ToolDefinition(
            name="divide",
            description="Divide the first number by the second number.",
            input_schema=BinaryMathInput,
            func=divide,
            side_effect=ToolSideEffect.READ_ONLY,
        ),
        ToolDefinition(
            name="async_wait",
            description="Wait asynchronously for a specified number of seconds.",
            input_schema=AsyncWaitInput,
            func=async_wait,
            timeout_seconds=async_timeout_seconds,
            side_effect=ToolSideEffect.READ_ONLY,
        ),
        ToolDefinition(
            name="raise_error",
            description="Intentionally raise an exception for testing error handling.",
            input_schema=RaiseErrorInput,
            func=raise_error,
            side_effect=ToolSideEffect.READ_ONLY,
        ),
        ToolDefinition(
            name="create_ticket",
            description="Simulate creating a bug ticket (state-changing, requires approval).",
            input_schema=CreateTicketInput,
            func=create_ticket,
            side_effect=ToolSideEffect.STATE_CHANGING,
            requires_approval=True,
        ),
    ]
    for tool in tools:
        registry.register(tool)
    return registry


def build_demo_registry(*, async_timeout_seconds: float = 0.25) -> ToolRegistry:
    """Create a fresh ToolRegistry populated with demonstration tools."""
    return register_demo_tools(
        ToolRegistry(),
        async_timeout_seconds=async_timeout_seconds,
    )
