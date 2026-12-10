"""Demonstration of harness behavior under failure, security, and recovery scenarios.

Usage:
    python scripts/demo_failure_recovery.py
"""

import asyncio

from testpilot.browser import BrowserSecurityPolicy, BrowserSession, register_browser_tools
from testpilot.config import Settings
from testpilot.guardrails import redact_secrets
from testpilot.harness import AgentHarness
from testpilot.llm import FakeLLMClient
from testpilot.models import AgentConfig, LLMFinishReason, LLMResponse, ToolCall
from testpilot.tools import ExecutionPolicy, ToolRegistry


async def main() -> None:
    print("=== 1. Unauthorized URL / SSRF Block + Intelligent Recovery ===")
    policy = BrowserSecurityPolicy(allowed_origins=["http://127.0.0.1:8000"])
    fake_llm = FakeLLMClient(
        [
            # Model tries an unauthorized cloud metadata SSRF URL
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="ssrf_1",
                        name="navigate",
                        arguments={"url": "http://169.254.169.254/latest/meta-data/"},
                    )
                ],
                finish_reason=LLMFinishReason.TOOL_CALLS,
                model="gemini-3.8-flash",
            ),
            # Model tries invalid arguments
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="bad_arg_1",
                        name="resize_viewport",
                        arguments={"width": "narrow", "height": 800},
                    )
                ],
                finish_reason=LLMFinishReason.TOOL_CALLS,
                model="gemini-3.8-flash",
            ),
            # Model recovers and finishes cleanly
            LLMResponse(
                text="SSRF and invalid argument attempts were blocked by harness guardrails.",
                finish_reason=LLMFinishReason.STOP,
                model="gemini-3.8-flash",
            ),
        ]
    )

    async with BrowserSession(security_policy=policy) as session:
        registry = ToolRegistry()
        register_browser_tools(registry, session)
        async with AgentHarness(
            settings=Settings(_env_file=None),
            tool_registry=registry,
            llm_client=fake_llm,
            execution_policy=ExecutionPolicy(allow_state_changing=True),
            db_path=":memory:",
        ) as harness:
            res = await harness.run_objective("Demonstrate SSRF and validation recovery")
            print(f"Final status: {res.state.status.value}")
            for call, tr in zip(res.state.tool_calls, res.state.tool_results):
                print(
                    f"  Tool {call.name} -> success={tr.success}, "
                    f"error_code={tr.error_code.value if tr.error_code else None}, error={tr.error}"
                )
            print(f"Summary: {res.state.summary}")

    print("\n=== 2. Repeated Tool-Call Loop Detection ===")
    loop_llm = FakeLLMClient(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(id=f"loop_{i}", name="get_console_errors", arguments={})
                ],
                finish_reason=LLMFinishReason.TOOL_CALLS,
                model="gemini-3.8-flash",
            )
            for i in range(5)
        ]
    )
    async with BrowserSession(security_policy=policy) as session:
        registry = ToolRegistry()
        register_browser_tools(registry, session)
        async with AgentHarness(
            settings=Settings(_env_file=None),
            tool_registry=registry,
            llm_client=loop_llm,
            db_path=":memory:",
        ) as harness:
            res = await harness.run_objective(
                "Demonstrate loop detection",
                config=AgentConfig(max_repeated_tool_calls=3),
            )
            print(f"Final status: {res.state.status.value}")
            print(f"Reason: {res.state.error}")

    print("\n=== 3. Secret Redaction ===")
    sample = "Connection failed with key AIzaSyDemoSecret1234567890"
    print("Raw:     ", sample)
    print("Redacted:", redact_secrets(sample))


if __name__ == "__main__":
    asyncio.run(main())
