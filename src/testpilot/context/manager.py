"""Context manager for token-budgeted, protocol-safe Gemini context assembly."""

import json
from typing import Any, Sequence

from pydantic import BaseModel, Field

from testpilot.models import LLMMessage, MessageRole
from testpilot.tools.definition import ToolDefinition


class ContextConfig(BaseModel):
    """Configuration governing context window sizing and compaction."""

    max_context_tokens: int = Field(default=16000, ge=64)
    min_recent_units: int = Field(default=1, ge=1)


class ContextWindow(BaseModel):
    """Prepared context ready to pass to `LLMClient.generate(...)`."""

    system_instruction: str | None = None
    messages: list[LLMMessage] = Field(default_factory=list)
    estimated_tokens: int = Field(default=0, ge=0)
    tool_schema_tokens: int = Field(default=0, ge=0)
    total_history_messages: int = Field(default=0, ge=0)
    included_messages: int = Field(default=0, ge=0)
    compacted_messages: int = Field(default=0, ge=0)
    was_compacted: bool = False


def estimate_text_tokens(text: str | None) -> int:
    """Estimate token count for text using a deterministic ~4 chars/token heuristic."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def estimate_tools_tokens(tools: Sequence[ToolDefinition]) -> int:
    """Estimate token count for registered tool schemas sent to the LLM."""
    if not tools:
        return 0
    total = 0
    for tool in tools:
        schema = tool.input_schema.model_json_schema()
        total += 12 + estimate_text_tokens(tool.name) + estimate_text_tokens(tool.description)
        total += estimate_text_tokens(json.dumps(schema, default=str))
    return total


def _summarize_omitted_units(units: Sequence[Sequence[LLMMessage]], *, max_chars: int = 1200) -> str:
    """Build a compact factual summary of compacted history (pages, findings, actions)."""
    pages: list[str] = []
    findings: list[str] = []
    passed: list[str] = []
    actions: list[str] = []

    for unit in units:
        for msg in unit:
            for tc in msg.tool_calls:
                if tc.name in {"record_suspected_bug", "report_suspected_bug"}:
                    title = str(tc.arguments.get("title", "")).strip()
                    if title and title not in findings:
                        findings.append(title)
                elif tc.name == "record_passed_check":
                    feat = str(tc.arguments.get("feature", "")).strip()
                    if feat and feat not in passed:
                        passed.append(feat)
            for res in msg.tool_results:
                status = "ok" if res.success else f"err:{res.error_code.value if res.error_code else 'fail'}"
                actions.append(f"{res.tool_name}({status})")
                if res.success and isinstance(res.output, dict):
                    url = res.output.get("url")
                    if isinstance(url, str) and url and url not in pages:
                        pages.append(url)

    lines: list[str] = []
    if pages:
        lines.append(f"Visited URLs: {', '.join(pages[:8])}")
    if findings:
        lines.append(f"Reported findings: {'; '.join(findings[:6])}")
    if passed:
        lines.append(f"Passed checks: {'; '.join(passed[:6])}")
    if actions:
        lines.append(f"Earlier actions ({len(actions)}): {', '.join(actions[-10:])}")
    summary = " | ".join(lines)
    if len(summary) > max_chars:
        summary = summary[: max_chars - 3] + "..."
    return summary


def estimate_message_tokens(message: LLMMessage) -> int:
    """Estimate token count for a single `LLMMessage` including tool calls/results."""
    tokens = 4 + estimate_text_tokens(message.text)
    for tc in message.tool_calls:
        tokens += 6 + estimate_text_tokens(tc.name)
        tokens += estimate_text_tokens(json.dumps(tc.arguments, default=str))
    for res in message.tool_results:
        tokens += 6 + estimate_text_tokens(res.tool_name)
        if res.output is not None:
            tokens += estimate_text_tokens(json.dumps(res.output, default=str))
        tokens += estimate_text_tokens(res.error)
    return tokens


def _has_function_call_parts(provider_content: Any) -> bool:
    """Return True if opaque provider_content contains Gemini function_call parts."""
    parts = getattr(provider_content, "parts", None) or []
    return any(getattr(part, "function_call", None) is not None for part in parts)


def _group_protocol_units(messages: Sequence[LLMMessage]) -> list[list[LLMMessage]]:
    """Group messages into atomic units that preserve Gemini call/response pairs.

    A `MODEL` message requesting tool calls (or containing `function_call` parts)
    is paired with its immediately following `TOOL` observation message so
    compaction never leaves an orphaned `function_call` or `function_response`.
    """
    units: list[list[LLMMessage]] = []
    idx = 0
    total = len(messages)
    while idx < total:
        current = messages[idx]
        is_model_call = current.role == MessageRole.MODEL and (
            bool(current.tool_calls) or _has_function_call_parts(current.provider_content)
        )
        if is_model_call and idx + 1 < total and messages[idx + 1].role == MessageRole.TOOL:
            units.append([current, messages[idx + 1]])
            idx += 2
        else:
            units.append([current])
            idx += 1
    return units


class ContextManager:
    """Assembles bounded, Gemini-protocol-safe context windows from full history.

    Does not mutate or delete stored history in `MemoryManager`.
    """

    def __init__(self, config: ContextConfig | None = None) -> None:
        self._config = config or ContextConfig()

    def build_context(
        self,
        history: Sequence[LLMMessage],
        *,
        system_instruction: str | None = None,
        tools: Sequence[ToolDefinition] = (),
        max_context_tokens: int | None = None,
    ) -> ContextWindow:
        """Select messages from `history` that fit within the token budget.

        Always preserves:
        1. `system_instruction` (and accounts for `tools` schema tokens)
        2. The original user goal (first `USER` message)
        3. Atomic `(MODEL function_call, TOOL function_response)` pairs and their
           `provider_content` / `thought_signature` continuation metadata.
        """
        budget = (
            max_context_tokens
            if max_context_tokens is not None
            else self._config.max_context_tokens
        )

        # Extract any inline system messages if explicit system_instruction is absent
        non_system: list[LLMMessage] = []
        inline_system: list[str] = []
        for msg in history:
            if msg.role == MessageRole.SYSTEM:
                if msg.text:
                    inline_system.append(msg.text)
            else:
                non_system.append(msg)

        resolved_system = system_instruction
        if resolved_system is None and inline_system:
            resolved_system = "\n".join(inline_system)

        total_history = len(non_system)
        system_tokens = estimate_text_tokens(resolved_system)
        tool_tokens = estimate_tools_tokens(tools)

        if not non_system:
            return ContextWindow(
                system_instruction=resolved_system,
                messages=[],
                estimated_tokens=system_tokens + tool_tokens,
                tool_schema_tokens=tool_tokens,
                total_history_messages=0,
                included_messages=0,
                compacted_messages=0,
                was_compacted=False,
            )

        # Preserve the original user goal (first USER message)
        goal_index = next(
            (i for i, m in enumerate(non_system) if m.role == MessageRole.USER),
            None,
        )
        prefix_messages: list[LLMMessage] = []
        remaining_messages: list[LLMMessage] = []

        if goal_index is not None:
            prefix_messages = [non_system[goal_index]]
            remaining_messages = non_system[:goal_index] + non_system[goal_index + 1 :]
        else:
            remaining_messages = list(non_system)

        used_tokens = (
            system_tokens
            + tool_tokens
            + sum(estimate_message_tokens(m) for m in prefix_messages)
        )

        units = _group_protocol_units(remaining_messages)
        selected_units_reversed: list[list[LLMMessage]] = []

        for unit in reversed(units):
            unit_tokens = sum(estimate_message_tokens(m) for m in unit)
            within_budget = (used_tokens + unit_tokens) <= budget
            must_keep_recent = len(selected_units_reversed) < self._config.min_recent_units
            if within_budget or must_keep_recent:
                selected_units_reversed.append(unit)
                used_tokens += unit_tokens
            else:
                break

        selected_tail: list[LLMMessage] = []
        for unit in reversed(selected_units_reversed):
            selected_tail.extend(unit)

        omitted_unit_count = len(units) - len(selected_units_reversed)
        omitted_units = units[:omitted_unit_count] if omitted_unit_count > 0 else []

        final_messages = prefix_messages + selected_tail
        included_count = len(final_messages)
        compacted_count = total_history - included_count
        was_compacted = compacted_count > 0

        if was_compacted:
            summary = _summarize_omitted_units(omitted_units)
            note = (
                f"[Context note: {compacted_count} earlier history message(s) omitted to fit "
                f"the {budget}-token context budget; full history remains persisted."
                + (f" Summary: {summary}]" if summary else "]")
            )
            resolved_system = f"{resolved_system}\n\n{note}" if resolved_system else note
            used_tokens += estimate_text_tokens(note)

        return ContextWindow(
            system_instruction=resolved_system,
            messages=final_messages,
            estimated_tokens=used_tokens,
            tool_schema_tokens=tool_tokens,
            total_history_messages=total_history,
            included_messages=included_count,
            compacted_messages=compacted_count,
            was_compacted=was_compacted,
        )
