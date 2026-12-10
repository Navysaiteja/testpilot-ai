"""Adapter converting provider-independent ToolDefinitions to Gemini schemas."""

from typing import Any, Sequence

from google.genai import types

from testpilot.tools.definition import ToolDefinition

_JSON_TYPE_MAP: dict[str, types.Type] = {
    "string": types.Type.STRING,
    "integer": types.Type.INTEGER,
    "number": types.Type.NUMBER,
    "boolean": types.Type.BOOLEAN,
    "array": types.Type.ARRAY,
    "object": types.Type.OBJECT,
}

_UNSUPPORTED_KEYWORDS = ("oneOf", "allOf", "not", "patternProperties")


class UnsupportedSchemaError(ValueError):
    """Raised when a Pydantic schema uses features unsupported by Gemini tools."""


def _resolve_ref(
    ref: str,
    defs: dict[str, Any],
    seen_refs: frozenset[str],
) -> tuple[dict[str, Any], frozenset[str]]:
    """Resolve a local JSON Schema `$ref` against `$defs`."""
    prefix = "#/$defs/"
    if not ref.startswith(prefix):
        raise UnsupportedSchemaError(f"Unsupported external or relative $ref: '{ref}'.")
    def_name = ref[len(prefix) :]
    if def_name in seen_refs:
        raise UnsupportedSchemaError(f"Recursive schema reference '{def_name}' is not supported.")
    target = defs.get(def_name)
    if not isinstance(target, dict):
        raise UnsupportedSchemaError(f"Missing schema definition for $ref '{ref}'.")
    return target, seen_refs | {def_name}


def _convert_schema_node(
    node: dict[str, Any],
    defs: dict[str, Any],
    seen_refs: frozenset[str] = frozenset(),
) -> types.Schema:
    """Convert a JSON Schema node into a Gemini `types.Schema`."""
    for kw in _UNSUPPORTED_KEYWORDS:
        if kw in node:
            raise UnsupportedSchemaError(
                f"JSON Schema keyword '{kw}' is not supported by Gemini function declarations."
            )

    if "$ref" in node:
        resolved, next_seen = _resolve_ref(node["$ref"], defs, seen_refs)
        schema = _convert_schema_node(resolved, defs, next_seen)
        if "description" in node and not schema.description:
            schema.description = node["description"]
        return schema

    if "anyOf" in node:
        variants = node["anyOf"]
        non_null = [v for v in variants if v != {"type": "null"}]
        has_null = len(non_null) < len(variants)
        if not has_null or len(non_null) != 1:
            raise UnsupportedSchemaError(
                "Only single-type Optional[T] (T | None) unions are supported in Gemini schemas."
            )
        inner = _convert_schema_node(non_null[0], defs, seen_refs)
        inner.nullable = True
        if "description" in node and not inner.description:
            inner.description = node["description"]
        return inner

    raw_type = node.get("type")
    if isinstance(raw_type, list):
        non_null_types = [t for t in raw_type if t != "null"]
        if len(non_null_types) != 1:
            raise UnsupportedSchemaError(f"Multi-type list {raw_type} is not supported.")
        raw_type = non_null_types[0]
        nullable = "null" in node["type"]
    else:
        nullable = None

    if "enum" in node:
        enum_values = [str(v) for v in node["enum"]]
        gemini_type = _JSON_TYPE_MAP.get(raw_type, types.Type.STRING) if raw_type else types.Type.STRING
        return types.Schema(
            type=gemini_type,
            enum=enum_values,
            description=node.get("description"),
            nullable=nullable,
        )

    if raw_type not in _JSON_TYPE_MAP:
        raise UnsupportedSchemaError(f"Unsupported JSON Schema type: '{raw_type}'.")

    gemini_type = _JSON_TYPE_MAP[raw_type]
    properties: dict[str, types.Schema] | None = None
    required: list[str] | None = None
    items: types.Schema | None = None

    if gemini_type == types.Type.OBJECT:
        raw_props = node.get("properties", {})
        properties = {
            prop_name: _convert_schema_node(prop_schema, defs, seen_refs)
            for prop_name, prop_schema in raw_props.items()
        }
        if "required" in node:
            required = list(node["required"])
    elif gemini_type == types.Type.ARRAY:
        raw_items = node.get("items")
        if not isinstance(raw_items, dict):
            raise UnsupportedSchemaError("Array schema must define an 'items' object schema.")
        items = _convert_schema_node(raw_items, defs, seen_refs)

    return types.Schema(
        type=gemini_type,
        description=node.get("description"),
        format=node.get("format"),
        nullable=nullable,
        properties=properties,
        required=required,
        items=items,
        minimum=node.get("minimum"),
        maximum=node.get("maximum"),
        min_length=node.get("minLength"),
        max_length=node.get("maxLength"),
        min_items=node.get("minItems"),
        max_items=node.get("maxItems"),
        pattern=node.get("pattern"),
    )


def to_gemini_function_declaration(tool: ToolDefinition) -> types.FunctionDeclaration:
    """Convert a `ToolDefinition` into a Gemini `FunctionDeclaration`.

    Internal metadata (`func`, `timeout_seconds`, `requires_approval`,
    `side_effect`) is never exposed to Gemini.
    """
    json_schema = tool.input_schema.model_json_schema()
    defs = json_schema.get("$defs", {})
    parameters = _convert_schema_node(json_schema, defs)

    return types.FunctionDeclaration(
        name=tool.name,
        description=tool.description,
        parameters=parameters,
    )


def to_gemini_tool(tools: Sequence[ToolDefinition]) -> types.Tool:
    """Bundle a sequence of `ToolDefinition`s into a Gemini `types.Tool`."""
    declarations = [to_gemini_function_declaration(tool) for tool in tools]
    return types.Tool(function_declarations=declarations)
