"""End-to-end autonomous website QA demonstration using AgentHarness + Playwright.

Starts the NovaShop demo site on a local ephemeral port, creates an isolated
BrowserSession restricted to that origin, registers all 9 Playwright tools,
and runs the AgentHarness.

Usage:
    python scripts/demo_qa_agent.py --mode live
    python scripts/demo_qa_agent.py --mode offline
"""

import argparse
import asyncio
from contextlib import asynccontextmanager
import socket
import threading
import time
from typing import AsyncIterator

import uvicorn

from testpilot.browser import (
    BrowserSecurityPolicy,
    BrowserSession,
    build_qa_system_prompt,
    register_browser_tools,
)
from testpilot.config import get_settings
from testpilot.demo_site import demo_site_app
from testpilot.harness import AgentHarness
from testpilot.llm import FakeLLMClient, GeminiLLMClient, LLMClient
from testpilot.models import LLMFinishReason, LLMResponse, TokenUsage, ToolCall
from testpilot.tools import ExecutionPolicy, ToolRegistry


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@asynccontextmanager
async def run_local_demo_site() -> AsyncIterator[str]:
    """Run NovaShop in a background thread on an ephemeral localhost port."""
    port = _find_free_port()
    config = uvicorn.Config(
        demo_site_app,
        host="127.0.0.1",
        port=port,
        log_level="error",
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        await asyncio.sleep(0.05)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=3.0)


def _build_offline_qa_llm(base_url: str, model_name: str) -> FakeLLMClient:
    """Scripted multi-step QA exploration for offline environments without an API key."""
    return FakeLLMClient(
        [
            LLMResponse(
                tool_calls=[ToolCall(id="q1", name="navigate", arguments={"url": base_url})],
                finish_reason=LLMFinishReason.TOOL_CALLS,
                model=model_name,
                usage=TokenUsage(total_tokens=100),
            ),
            LLMResponse(
                tool_calls=[ToolCall(id="q2", name="inspect_page", arguments={})],
                finish_reason=LLMFinishReason.TOOL_CALLS,
                model=model_name,
                usage=TokenUsage(total_tokens=140),
            ),
            LLMResponse(
                tool_calls=[
                    ToolCall(id="q3", name="fill", arguments={"selector": "#search-input", "value": "discount"}),
                    ToolCall(id="q4", name="click", arguments={"selector": "#search-btn"}),
                ],
                finish_reason=LLMFinishReason.TOOL_CALLS,
                model=model_name,
                usage=TokenUsage(total_tokens=160),
            ),
            LLMResponse(
                tool_calls=[
                    ToolCall(id="q5", name="get_network_errors", arguments={}),
                    ToolCall(id="q6", name="get_console_errors", arguments={}),
                    ToolCall(id="q7", name="screenshot", arguments={"label": "search_bug"}),
                ],
                finish_reason=LLMFinishReason.TOOL_CALLS,
                model=model_name,
                usage=TokenUsage(total_tokens=180),
            ),
            LLMResponse(
                tool_calls=[
                    ToolCall(id="q8", name="reset_page", arguments={}),
                    ToolCall(id="q9", name="resize_viewport", arguments={"width": 375, "height": 812}),
                    ToolCall(id="q10", name="screenshot", arguments={"label": "mobile_layout"}),
                ],
                finish_reason=LLMFinishReason.TOOL_CALLS,
                model=model_name,
                usage=TokenUsage(total_tokens=200),
            ),
            LLMResponse(
                text=(
                    "QA Findings:\n"
                    "1. Search for 'discount' returns HTTP 500 from /api/search and triggers a JS TypeError.\n"
                    "2. Mobile viewport (375x812) exhibits horizontal overflow."
                ),
                tool_calls=[],
                finish_reason=LLMFinishReason.STOP,
                model=model_name,
                usage=TokenUsage(total_tokens=220),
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
            print("Live Gemini QA exploration remains unverified without valid credentials.")
            print("Re-running in offline mode with FakeLLMClient...\n")
            mode = "offline"

    async with run_local_demo_site() as base_url:
        print(f"NovaShop demo site running at {base_url}")
        policy = BrowserSecurityPolicy(allowed_origins=[base_url])

        llm_client: LLMClient = (
            GeminiLLMClient(settings)
            if mode == "live"
            else _build_offline_qa_llm(base_url, settings.gemini_model)
        )

        async with BrowserSession(security_policy=policy) as session:
            registry = ToolRegistry()
            register_browser_tools(registry, session)

            async with AgentHarness(
                settings=settings,
                tool_registry=registry,
                llm_client=llm_client,
                execution_policy=ExecutionPolicy(allow_state_changing=True),
                db_path=":memory:",
            ) as harness:
                result = await harness.run_objective(
                    f"Perform an autonomous QA audit of {base_url} and report any bugs with evidence.",
                    system_instruction=build_qa_system_prompt(base_url),
                )
                state = result.state
                print(f"Run ID: {state.run_id}")
                print(f"Status: {state.status.value}")
                print(f"Steps: {state.current_step}")
                print(f"Tool calls executed: {len(state.tool_calls)}")
                for call, res in zip(state.tool_calls, state.tool_results):
                    print(f"  - {call.name}({call.arguments}) -> success={res.success}")
                print(f"\nQA Report Summary:\n{state.summary}")


def main() -> None:
    parser = argparse.ArgumentParser(description="E2E Playwright QA agent demonstration")
    parser.add_argument("--mode", choices=["offline", "live"], default="live")
    args = parser.parse_args()
    asyncio.run(run_demo(args.mode))


if __name__ == "__main__":
    main()
