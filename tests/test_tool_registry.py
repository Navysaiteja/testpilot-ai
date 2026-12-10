"""Tests for ToolDefinition and ToolRegistry."""

import pytest
from pydantic import Field

from testpilot.tools import (
    DuplicateToolError,
    ToolDefinition,
    ToolInputSchema,
    ToolRegistry,
    ToolSideEffect,
)
from testpilot.tools.demo_tools import BinaryMathInput, add, build_demo_registry


class EmptyInput(ToolInputSchema):
    """Empty schema for parameterless tools."""


def _ping() -> str:
    return "pong"


def test_register_lookup_and_list_tools() -> None:
    """Tools can be registered, looked up, checked, and listed in order."""
    registry = ToolRegistry()
    tool = ToolDefinition(
        name="add",
        description="Add two numbers.",
        input_schema=BinaryMathInput,
        func=add,
    )

    registry.register(tool)

    assert len(registry) == 1
    assert registry.has_tool("add") is True
    assert "add" in registry
    assert registry.has_tool("missing") is False
    assert registry.get("add") is tool
    assert registry.get("missing") is None
    assert registry.list_tools() == [tool]


def test_duplicate_registration_is_rejected() -> None:
    """Registering two tools with the same name raises DuplicateToolError."""
    registry = ToolRegistry()
    tool = ToolDefinition(
        name="ping",
        description="Ping check.",
        input_schema=EmptyInput,
        func=_ping,
    )
    registry.register(tool)

    with pytest.raises(DuplicateToolError, match="ping"):
        registry.register(tool)


def test_export_openai_tools_sanitizes_internal_metadata() -> None:
    """LLM-facing schemas expose name, description, and parameters only."""
    registry = build_demo_registry()
    exported = registry.export_openai_tools()

    assert len(exported) == 7
    add_schema = next(item for item in exported if item["function"]["name"] == "add")

    assert add_schema["type"] == "function"
    fn = add_schema["function"]
    assert set(fn.keys()) == {"name", "description", "parameters"}
    assert fn["description"] == "Add two numbers together."

    params = fn["parameters"]
    assert params["type"] == "object"
    assert params["additionalProperties"] is False
    assert set(params["properties"].keys()) == {"a", "b"}
    assert set(params["required"]) == {"a", "b"}

    # Ensure internal implementation details are not leaked
    serialized = str(exported)
    assert "timeout_seconds" not in serialized
    assert "requires_approval" not in serialized
    assert "side_effect" not in serialized


def test_tool_definition_validation() -> None:
    """ToolDefinition validates non-empty names, schemas, callables, and timeouts."""

    class ValidInput(ToolInputSchema):
        x: int = Field(..., description="Value")

    with pytest.raises(ValueError):
        ToolDefinition(name=" ", description="desc", input_schema=ValidInput, func=_ping)

    with pytest.raises(ValueError):
        ToolDefinition(name="ok", description="desc", input_schema=ValidInput, func=_ping, timeout_seconds=0)

    with pytest.raises(TypeError):
        ToolDefinition(name="ok", description="desc", input_schema=dict, func=_ping)  # type: ignore[arg-type]
