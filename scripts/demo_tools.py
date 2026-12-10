"""Runnable Phase 2 demonstration of ToolRegistry and ToolExecutor.

Constructs ToolCall objects manually (no LLM API required) and prints
structured ToolExecutionResult observations for each scenario.
"""

import asyncio
import json

from testpilot.models import ToolCall
from testpilot.tools import ExecutionPolicy, ToolExecutor
from testpilot.tools.demo_tools import build_demo_registry


def _print_result(label: str, result_json: str) -> None:
    print(f"\n--- {label} ---")
    print(result_json)


async def main() -> None:
    registry = build_demo_registry(async_timeout_seconds=0.2)
    executor = ToolExecutor(registry=registry)

    print("Exported OpenAI-compatible tool names:")
    print(
        json.dumps(
            [item["function"]["name"] for item in registry.export_openai_tools()],
            indent=2,
        )
    )

    scenarios: list[tuple[str, ToolCall, ExecutionPolicy | None, set[str] | None]] = [
        (
            "1. Successful sync call (add)",
            ToolCall(id="call_add", name="add", arguments={"a": 12, "b": 8}),
            None,
            None,
        ),
        (
            "2. Successful async call (async_wait within timeout)",
            ToolCall(id="call_async_ok", name="async_wait", arguments={"delay_seconds": 0.05}),
            None,
            None,
        ),
        (
            "3. Invalid arguments (unexpected key)",
            ToolCall(id="call_bad_args", name="multiply", arguments={"a": 2, "b": 3, "c": 9}),
            None,
            None,
        ),
        (
            "4. Unknown tool",
            ToolCall(id="call_unknown", name="drop_database", arguments={}),
            None,
            None,
        ),
        (
            "5. Division by zero",
            ToolCall(id="call_div_zero", name="divide", arguments={"a": 10, "b": 0}),
            None,
            None,
        ),
        (
            "6. Intentional tool exception",
            ToolCall(id="call_err", name="raise_error", arguments={"reason": "Simulated crash"}),
            None,
            None,
        ),
        (
            "7. Timeout handling (async_wait exceeds 0.2s)",
            ToolCall(id="call_timeout", name="async_wait", arguments={"delay_seconds": 0.5}),
            None,
            None,
        ),
        (
            "8. Permission denied (state-changing tool under default policy)",
            ToolCall(
                id="call_ticket_denied",
                name="create_ticket",
                arguments={"title": "Checkout button unresponsive", "severity": "high"},
            ),
            None,
            None,
        ),
        (
            "9. Approval required (state-changing allowed, but no approval granted)",
            ToolCall(
                id="call_ticket_needs_approval",
                name="create_ticket",
                arguments={"title": "Checkout button unresponsive", "severity": "high"},
            ),
            ExecutionPolicy(allow_state_changing=True),
            None,
        ),
        (
            "10. Approved state-changing execution",
            ToolCall(
                id="call_ticket_approved",
                name="create_ticket",
                arguments={"title": "Checkout button unresponsive", "severity": "high"},
            ),
            ExecutionPolicy(allow_state_changing=True),
            {"call_ticket_approved"},
        ),
    ]

    for label, call, policy_override, approved_ids in scenarios:
        result = await executor.execute(
            call,
            policy_override=policy_override,
            approved_call_ids=approved_ids,
        )
        _print_result(label, result.model_dump_json(indent=2))


if __name__ == "__main__":
    asyncio.run(main())
