"""Tests for Gemini schema adapter converting Pydantic models to FunctionDeclarations."""

from enum import Enum
from typing import Literal

from google.genai import types
from pydantic import BaseModel, Field
import pytest

from testpilot.llm import (
    UnsupportedSchemaError,
    to_gemini_function_declaration,
    to_gemini_tool,
)
from testpilot.tools import ToolDefinition, ToolInputSchema, ToolSideEffect


class Priority(str, Enum):
    LOW = "low"
    HIGH = "high"


class NestedTarget(BaseModel):
    selector: str = Field(..., description="CSS selector")
    timeout_ms: int = Field(default=5000, description="Timeout in ms")


class ComplexActionInput(ToolInputSchema):
    url: str = Field(..., description="Target URL")
    retries: int = Field(default=1, ge=0, le=5)
    headless: bool = True
    priority: Priority = Priority.LOW
    tags: list[str] = Field(default_factory=list)
    note: str | None = Field(default=None, description="Optional note")
    target: NestedTarget


class UnsupportedUnionInput(ToolInputSchema):
    value: int | str


def _noop(**kwargs: object) -> str:
    return "ok"


def test_complex_schema_converts_to_gemini_function_declaration() -> None:
    """Primitives, enums, arrays, optional fields, and nested objects convert cleanly."""
    tool = ToolDefinition(
        name="inspect_page",
        description="Inspect a page element.",
        input_schema=ComplexActionInput,
        func=_noop,
        timeout_seconds=15.0,
        side_effect=ToolSideEffect.READ_ONLY,
        requires_approval=True,
    )

    decl = to_gemini_function_declaration(tool)
    assert isinstance(decl, types.FunctionDeclaration)
    assert decl.name == "inspect_page"
    assert decl.description == "Inspect a page element."

    params = decl.parameters
    assert params is not None
    assert params.type == types.Type.OBJECT
    assert set(params.required or []) == {"url", "target"}

    props = params.properties or {}
    assert props["url"].type == types.Type.STRING
    assert props["retries"].type == types.Type.INTEGER
    assert props["headless"].type == types.Type.BOOLEAN
    assert props["priority"].enum == ["low", "high"]
    assert props["tags"].type == types.Type.ARRAY
    assert props["tags"].items is not None
    assert props["tags"].items.type == types.Type.STRING
    assert props["note"].nullable is True
    assert props["note"].type == types.Type.STRING
    assert props["target"].type == types.Type.OBJECT
    assert "selector" in (props["target"].properties or {})

    # Internal metadata must not appear in serialized declaration
    dumped = decl.model_dump_json()
    assert "requires_approval" not in dumped
    assert "timeout_seconds" not in dumped
    assert "side_effect" not in dumped


def test_to_gemini_tool_bundles_multiple_declarations() -> None:
    """to_gemini_tool wraps multiple ToolDefinitions in a single types.Tool."""
    class SimpleInput(ToolInputSchema):
        mode: Literal["fast", "full"] = "fast"

    t1 = ToolDefinition(name="t1", description="First", input_schema=SimpleInput, func=_noop)
    t2 = ToolDefinition(name="t2", description="Second", input_schema=SimpleInput, func=_noop)

    gemini_tool = to_gemini_tool([t1, t2])
    assert isinstance(gemini_tool, types.Tool)
    assert len(gemini_tool.function_declarations or []) == 2
    assert [fd.name for fd in (gemini_tool.function_declarations or [])] == ["t1", "t2"]


def test_unsupported_union_schema_is_rejected() -> None:
    """Non-nullable multi-type unions raise UnsupportedSchemaError."""
    tool = ToolDefinition(
        name="bad_union",
        description="Has unsupported union.",
        input_schema=UnsupportedUnionInput,
        func=_noop,
    )
    with pytest.raises(UnsupportedSchemaError, match="Optional"):
        to_gemini_function_declaration(tool)
