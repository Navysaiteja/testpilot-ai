"""Centralized tool registry and OpenAI-compatible schema exporter."""

from typing import Any

from testpilot.tools.definition import ToolDefinition


class DuplicateToolError(ValueError):
    """Raised when attempting to register a tool with an already-registered name."""


class ToolRegistry:
    """Stores tool definitions and exports sanitized LLM-facing tool schemas.

    The registry is domain-agnostic and independent of Playwright, FastAPI, or
    any specific LLM SDK.
    """

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, tool: ToolDefinition) -> None:
        """Register a tool definition, rejecting duplicate names."""
        if tool.name in self._tools:
            raise DuplicateToolError(f"Tool '{tool.name}' is already registered.")
        self._tools[tool.name] = tool

    def get(self, name: str) -> ToolDefinition | None:
        """Return the tool definition for `name`, or None if not found."""
        return self._tools.get(name)

    def has_tool(self, name: str) -> bool:
        """Return True if a tool with `name` is registered."""
        return name in self._tools

    def list_tools(self) -> list[ToolDefinition]:
        """Return all registered tool definitions in registration order."""
        return list(self._tools.values())

    def __contains__(self, name: str) -> bool:
        return self.has_tool(name)

    def __len__(self) -> int:
        return len(self._tools)

    @staticmethod
    def build_parameters_schema(tool: ToolDefinition) -> dict[str, Any]:
        """Generate a clean JSON Schema dict from the tool's Pydantic input model."""
        schema = tool.input_schema.model_json_schema()
        schema.pop("title", None)
        schema.setdefault("type", "object")
        schema.setdefault("properties", {})
        schema["additionalProperties"] = False
        return schema

    def to_openai_tool(self, tool: ToolDefinition) -> dict[str, Any]:
        """Format a single tool in OpenAI Chat Completions function-calling format.

        Internal metadata (callable reference, timeouts, approval flags, and
        side-effect classification) is intentionally excluded from LLM output.
        """
        return {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": self.build_parameters_schema(tool),
            },
        }

    def export_openai_tools(self) -> list[dict[str, Any]]:
        """Export all registered tools in OpenAI Chat Completions format."""
        return [self.to_openai_tool(tool) for tool in self._tools.values()]
