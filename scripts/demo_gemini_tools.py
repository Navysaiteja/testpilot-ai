"""Phase 3 end-to-end demonstration of Gemini native function calling + ToolExecutor.

Supports two modes:
- offline (default when GEMINI_API_KEY is unset): uses FakeLLMClient
- live: calls the real Google Gemini API via GeminiLLMClient

Usage:
    python scripts/demo_gemini_tools.py --mode offline
    python scripts/demo_gemini_tools.py --mode live
"""

import argparse
import asyncio
import json

from testpilot.config import get_settings
from testpilot.llm import (
    FakeLLMClient,
    GeminiLLMClient,
    LLMClient,
    to_gemini_tool,
)
from testpilot.models import (
    LLMFinishReason,
    LLMMessage,
    LLMResponse,
    MessageRole,
    TokenUsage,
    ToolCall,
    ToolExecutionResult,
)
from testpilot.tools import ToolExecutor
from testpilot.tools.demo_tools import build_demo_registry


def _build_offline_client(model_name: str) -> FakeLLMClient:
    """Create a deterministic FakeLLMClient simulating a 1-round multiply call."""
    first_turn = LLMResponse(
        text=None,
        tool_calls=[
            ToolCall(
                id="corr_demo_multiply",
                name="multiply",
                arguments={"a": 25, "b": 12},
                provider_call_id=None,
            )
        ],
        finish_reason=LLMFinishReason.TOOL_CALLS,
        model=model_name,
        usage=TokenUsage(input_tokens=84, output_tokens=16, total_tokens=100),
    )
    second_turn = LLMResponse(
        text="25 multiplied by 12 is 300.",
        tool_calls=[],
        finish_reason=LLMFinishReason.STOP,
        model=model_name,
        usage=TokenUsage(input_tokens=118, output_tokens=11, total_tokens=129),
    )
    return FakeLLMClient([first_turn, second_turn])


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

    client: LLMClient
    if mode == "live":
        print(f"Running LIVE demonstration with model: {settings.gemini_model}")
        client = GeminiLLMClient(settings=settings)
    else:
        print(f"Running OFFLINE demonstration (FakeLLMClient) simulating {settings.gemini_model}")
        client = _build_offline_client(settings.gemini_model)

    # 1. Retrieve registered calculator tools and convert to Gemini declarations
    registry = build_demo_registry()
    calculator_tools = [
        tool for tool in registry.list_tools() if tool.name in {"add", "multiply", "divide"}
    ]
    gemini_tool = to_gemini_tool(calculator_tools)
    print(
        "Converted Gemini function declarations:",
        [fd.name for fd in (gemini_tool.function_declarations or [])],
    )

    executor = ToolExecutor(registry=registry)

    # 2. Prepare system instructions and user objective
    system_instruction = (
        "You are a precise assistant. Use the provided calculator tools for arithmetic."
    )
    objective = "Multiply 25 by 12 using the available calculator tool."
    messages: list[LLMMessage] = [LLMMessage(role=MessageRole.USER, text=objective)]

    print(f"\n[Step 1] Sending objective to LLM: {objective!r}")
    first_response = await client.generate(
        messages=messages,
        tools=calculator_tools,
        system_instruction=system_instruction,
    )
    print(
        f"First LLM response: finish_reason={first_response.finish_reason.value}, "
        f"usage={first_response.usage.model_dump()}"
    )

    if not first_response.tool_calls:
        print(f"Model answered directly without tool calls: {first_response.text}")
        return

    # 3. Execute every requested tool call via our custom ToolExecutor
    execution_results: list[ToolExecutionResult] = []
    for call in first_response.tool_calls:
        print(f"\n[Step 2] Model requested tool: {call.name} args={call.arguments}")
        result = await executor.execute(call)
        if call.provider_call_id:
            result = result.model_copy(
                update={
                    "metadata": {
                        **result.metadata,
                        "provider_call_id": call.provider_call_id,
                    }
                }
            )
        print("ToolExecutor result:")
        print(json.dumps(result.model_dump(mode="json"), indent=2))
        execution_results.append(result)

    # 4. Preserve original model response (including continuation metadata) & append observation
    messages.append(
        LLMMessage(
            role=MessageRole.MODEL,
            text=first_response.text,
            tool_calls=first_response.tool_calls,
            provider_content=first_response.raw_model_content,
        )
    )
    messages.append(LLMMessage(role=MessageRole.TOOL, tool_results=execution_results))

    # 5. Send updated conversation contents back to LLM for final response
    print("\n[Step 3] Sending tool observation back to LLM...")
    second_response = await client.generate(
        messages=messages,
        tools=calculator_tools,
        system_instruction=system_instruction,
    )
    print(
        f"Second LLM response: finish_reason={second_response.finish_reason.value}, "
        f"usage={second_response.usage.model_dump()}"
    )

    if second_response.tool_calls:
        print(
            "\nNote: Model requested additional tool calls, but this Phase 3 demonstration "
            "intentionally supports only one tool-execution round. The autonomous loop will "
            "be implemented in Phase 4."
        )
    else:
        print(f"\nFinal Response:\n{second_response.text}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 Gemini function-calling demo")
    parser.add_argument(
        "--mode",
        choices=["offline", "live"],
        default="offline",
        help="Run offline with FakeLLMClient or live against Gemini API.",
    )
    args = parser.parse_args()
    asyncio.run(run_demo(args.mode))


if __name__ == "__main__":
    main()
