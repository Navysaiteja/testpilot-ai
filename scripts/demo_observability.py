"""Demonstration of structured execution traces, SQLite persistence, and RunMetrics.

Usage:
    python scripts/demo_observability.py
"""

import asyncio
import json

from testpilot.config import Settings
from testpilot.harness import AgentHarness
from testpilot.llm import FakeLLMClient
from testpilot.models import LLMFinishReason, LLMResponse, TokenUsage, ToolCall
from testpilot.tools.demo_tools import build_demo_registry


async def main() -> None:
    fake_llm = FakeLLMClient(
        [
            # Step 1: simulated retry + validation failure (bad argument type)
            LLMResponse(
                tool_calls=[ToolCall(id="t1", name="add", arguments={"a": "oops", "b": 5})],
                finish_reason=LLMFinishReason.TOOL_CALLS,
                model="gemini-3.8-flash",
                usage=TokenUsage(input_tokens=50, output_tokens=12, total_tokens=62),
                duration_ms=28.5,
                retry_count=1,
            ),
            # Step 2: model recovers and executes valid tool call
            LLMResponse(
                tool_calls=[ToolCall(id="t2", name="add", arguments={"a": 15, "b": 5})],
                finish_reason=LLMFinishReason.TOOL_CALLS,
                model="gemini-3.8-flash",
                usage=TokenUsage(input_tokens=70, output_tokens=12, total_tokens=82),
                duration_ms=22.1,
            ),
            # Step 3: final response
            LLMResponse(
                text="15 + 5 = 20.",
                finish_reason=LLMFinishReason.STOP,
                model="gemini-3.8-flash",
                usage=TokenUsage(input_tokens=85, output_tokens=8, total_tokens=93),
                duration_ms=18.4,
            ),
        ]
    )

    async with AgentHarness(
        settings=Settings(_env_file=None),
        tool_registry=build_demo_registry(),
        llm_client=fake_llm,
        db_path=":memory:",
    ) as harness:
        result = await harness.run_objective("Add 15 and 5")
        run_id = result.state.run_id
        print(f"=== Execution Trace for Run {run_id} ===")
        for ev in harness.get_events(run_id):
            print(
                f"#{ev.sequence:02d} [step={ev.step}] {ev.event_type.value:20s} "
                f"msg={ev.message!r} data={json.dumps(ev.data)}"
            )

        metrics = harness.get_metrics(run_id)
        print("\n=== Computed RunMetrics ===")
        print(metrics.model_dump_json(indent=2) if metrics else "None")


if __name__ == "__main__":
    asyncio.run(main())
