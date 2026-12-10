"""End-to-end multi-step AgentHarness + Orchestrator demonstration.

Objective:
    "Add 10 and 20, multiply the result by 5, then subtract 15."

Usage:
    python scripts/demo_agent_loop.py --mode offline
    python scripts/demo_agent_loop.py --mode live
"""

import argparse
import asyncio

from testpilot.config import get_settings
from testpilot.harness import AgentHarness
from testpilot.llm import FakeLLMClient, GeminiLLMClient, LLMClient
from testpilot.models import (
    LLMFinishReason,
    LLMResponse,
    TokenUsage,
    ToolCall,
)
from testpilot.tools import ToolRegistry
from testpilot.tools.demo_tools import BinaryMathInput, add, divide, multiply, subtract
from testpilot.tools.definition import ToolDefinition, ToolSideEffect


def _build_calculator_registry() -> ToolRegistry:
    registry = ToolRegistry()
    for name, desc, fn in [
        ("add", "Add two numbers together.", add),
        ("subtract", "Subtract the second number from the first number.", subtract),
        ("multiply", "Multiply two numbers together.", multiply),
        ("divide", "Divide the first number by the second number.", divide),
    ]:
        registry.register(
            ToolDefinition(
                name=name,
                description=desc,
                input_schema=BinaryMathInput,
                func=fn,
                side_effect=ToolSideEffect.READ_ONLY,
            )
        )
    return registry


def _build_offline_llm(model_name: str) -> FakeLLMClient:
    return FakeLLMClient(
        [
            LLMResponse(
                tool_calls=[ToolCall(id="step1_add", name="add", arguments={"a": 10, "b": 20})],
                finish_reason=LLMFinishReason.TOOL_CALLS,
                model=model_name,
                usage=TokenUsage(input_tokens=90, output_tokens=15, total_tokens=105),
            ),
            LLMResponse(
                tool_calls=[
                    ToolCall(id="step2_mul", name="multiply", arguments={"a": 30, "b": 5})
                ],
                finish_reason=LLMFinishReason.TOOL_CALLS,
                model=model_name,
                usage=TokenUsage(input_tokens=120, output_tokens=15, total_tokens=135),
            ),
            LLMResponse(
                tool_calls=[
                    ToolCall(id="step3_sub", name="subtract", arguments={"a": 150, "b": 15})
                ],
                finish_reason=LLMFinishReason.TOOL_CALLS,
                model=model_name,
                usage=TokenUsage(input_tokens=150, output_tokens=15, total_tokens=165),
            ),
            LLMResponse(
                text="The final result is 135 (10 + 20 = 30; 30 * 5 = 150; 150 - 15 = 135).",
                tool_calls=[],
                finish_reason=LLMFinishReason.STOP,
                model=model_name,
                usage=TokenUsage(input_tokens=180, output_tokens=22, total_tokens=202),
            ),
        ]
    )


async def run_demo(mode: str) -> None:
    settings = get_settings()
    if mode == "live":
        try:
            settings.require_gemini_api_key()
        except ValueError as exc:
            print(f"[LIVE MODE UNAVAILABLE] {exc}")
            print("Live Gemini API integration remains unverified without valid credentials.")
            print("Re-running in offline mode with FakeLLMClient...\n")
            mode = "offline"

    llm_client: LLMClient = (
        GeminiLLMClient(settings)
        if mode == "live"
        else _build_offline_llm(settings.gemini_model)
    )
    print(f"Running AgentHarness multi-step demo in {mode.upper()} mode...")

    objective = "Add 10 and 20, multiply the result by 5, then subtract 15."
    system_instruction = (
        "You are a precise math assistant. Always use the provided calculator tools "
        "for every arithmetic operation."
    )

    async with AgentHarness(
        settings=settings,
        tool_registry=_build_calculator_registry(),
        llm_client=llm_client,
        db_path=":memory:",
    ) as harness:
        result = await harness.run_objective(
            objective,
            system_instruction=system_instruction,
        )
        state = result.state
        print(f"\nRun ID: {state.run_id}")
        print(f"Status: {state.status.value}")
        print(f"Steps executed: {state.current_step}")
        print(f"Total tokens used: {state.total_tokens_used}")
        print("Tool calls & results:")
        for call, res in zip(state.tool_calls, state.tool_results):
            print(f"  - {call.name}{call.arguments} -> {res.output} (success={res.success})")
        print(f"Final Summary: {state.summary}")
        print(f"Events recorded: {len(result.events)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-step AgentHarness demo")
    parser.add_argument("--mode", choices=["offline", "live"], default="offline")
    args = parser.parse_args()
    asyncio.run(run_demo(args.mode))


if __name__ == "__main__":
    main()
