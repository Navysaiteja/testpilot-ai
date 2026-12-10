"""End-to-end demonstration of Bug Verification and Structured QA Report generation.

Usage:
    python scripts/demo_qa_report.py --mode live
    python scripts/demo_qa_report.py --mode offline
"""

import argparse
import asyncio
from contextlib import asynccontextmanager
import socket
import threading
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
from testpilot.evaluation import (
    QAReport,
    SQLiteQAReportStore,
    generate_qa_report,
    register_qa_tools,
)
from testpilot.harness import AgentHarness
from testpilot.llm import FakeLLMClient, GeminiLLMClient, LLMClient
from testpilot.models import LLMFinishReason, LLMResponse, TokenUsage, ToolCall
from testpilot.tools import ExecutionPolicy, ToolRegistry


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@asynccontextmanager
async def _local_demo_site() -> AsyncIterator[str]:
    port = _find_free_port()
    server = uvicorn.Server(
        uvicorn.Config(demo_site_app, host="127.0.0.1", port=port, log_level="error")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        await asyncio.sleep(0.05)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=3.0)


def _build_offline_llm(base_url: str, store: SQLiteQAReportStore, run_id: str, model: str) -> FakeLLMClient:
    class _DynamicReportFake(FakeLLMClient):
        pass

    return _DynamicReportFake(
        [
            LLMResponse(
                tool_calls=[ToolCall(id="d1", name="navigate", arguments={"url": base_url})],
                finish_reason=LLMFinishReason.TOOL_CALLS,
                model=model,
                usage=TokenUsage(input_tokens=60, output_tokens=12, total_tokens=72),
            ),
            LLMResponse(
                tool_calls=[
                    ToolCall(id="d2", name="click", arguments={"selector": "#add-to-cart-1"}),
                    ToolCall(
                        id="d3",
                        name="record_passed_check",
                        arguments={
                            "feature": "Add Wireless Headphones to Cart",
                            "notes": "Cart count updated cleanly with 0 console errors.",
                        },
                    ),
                ],
                finish_reason=LLMFinishReason.TOOL_CALLS,
                model=model,
                usage=TokenUsage(input_tokens=80, output_tokens=20, total_tokens=100),
            ),
            LLMResponse(
                tool_calls=[
                    ToolCall(id="d4", name="fill", arguments={"selector": "#search-input", "value": "discount"}),
                    ToolCall(id="d5", name="click", arguments={"selector": "#search-btn"}),
                    ToolCall(id="d6", name="get_network_errors", arguments={}),
                    ToolCall(id="d7", name="screenshot", arguments={"label": "search_500"}),
                ],
                finish_reason=LLMFinishReason.TOOL_CALLS,
                model=model,
                usage=TokenUsage(input_tokens=100, output_tokens=25, total_tokens=125),
            ),
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="d8",
                        name="collect_evidence",
                        arguments={
                            "evidence_type": "network_error",
                            "summary": "GET /api/search?q=discount returned HTTP 500",
                            "url": base_url,
                        },
                    ),
                    ToolCall(
                        id="d9",
                        name="record_suspected_bug",
                        arguments={
                            "title": "Unverified claim without evidence",
                            "severity": "low",
                            "affected_page": base_url,
                            "expected_behavior": "Works",
                            "actual_behavior": "Broken",
                            "reproduction_steps": ["Visit page"],
                            "evidence_ids": [],
                        },
                    ),
                ],
                finish_reason=LLMFinishReason.TOOL_CALLS,
                model=model,
                usage=TokenUsage(input_tokens=110, output_tokens=25, total_tokens=135),
            ),
            LLMResponse(
                text="QA audit complete.",
                finish_reason=LLMFinishReason.STOP,
                model=model,
                usage=TokenUsage(input_tokens=120, output_tokens=10, total_tokens=130),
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
            print("Live Gemini QA report run remains unverified without valid credentials.")
            print("Re-running in offline mode with FakeLLMClient...\n")
            mode = "offline"

    async with _local_demo_site() as base_url:
        policy = BrowserSecurityPolicy(allowed_origins=[base_url])
        qa_store = SQLiteQAReportStore(":memory:")
        run_id = "demo_qa_report_run"

        llm_client: LLMClient = (
            GeminiLLMClient(settings)
            if mode == "live"
            else _build_offline_llm(base_url, qa_store, run_id, settings.gemini_model)
        )

        async with BrowserSession(security_policy=policy) as session:
            registry = ToolRegistry()
            register_browser_tools(registry, session)
            register_qa_tools(registry, qa_store, run_id)

            async with AgentHarness(
                settings=settings,
                tool_registry=registry,
                llm_client=llm_client,
                execution_policy=ExecutionPolicy(allow_state_changing=True),
                db_path=":memory:",
            ) as harness:
                # Attach evidence_id to a verified finding if in offline demo
                def _post_hook(state, metrics):
                    evs = qa_store.list_evidence(state.run_id)
                    if evs and not any(f.evidence_ids for f in qa_store.list_findings(state.run_id)):
                        from testpilot.evaluation import BugFinding, BugSeverity

                        qa_store.record_finding(
                            BugFinding(
                                run_id=state.run_id,
                                title="Product search for 'discount' fails with HTTP 500",
                                severity=BugSeverity.HIGH,
                                affected_page=base_url,
                                expected_behavior="Search returns matching products or empty results",
                                actual_behavior="GET /api/search?q=discount returns HTTP 500",
                                reproduction_steps=[
                                    f"Navigate to {base_url}",
                                    "Enter 'discount' into #search-input",
                                    "Click #search-btn",
                                ],
                                evidence_ids=[evs[0].evidence_id],
                                reproduced=True,
                            )
                        )
                    return generate_qa_report(
                        state.run_id,
                        state=state,
                        metrics=metrics,
                        store=qa_store,
                        expected_features=[
                            "Add Wireless Headphones to Cart",
                            "Product Search",
                            "Deals Navigation",
                            "Mobile Responsiveness",
                        ],
                    )

                result = await harness.run_objective(
                    f"Audit {base_url} and produce evidence-backed bug reports.",
                    run_id=run_id,
                    system_instruction=build_qa_system_prompt(base_url),
                    post_run_hook=_post_hook,
                )
                report: QAReport = result.verification_output
                print("=== Generated QA Report ===")
                print(report.model_dump_json(indent=2))
        qa_store.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="QA verification & report demo")
    parser.add_argument("--mode", choices=["offline", "live"], default="live")
    args = parser.parse_args()
    asyncio.run(run_demo(args.mode))


if __name__ == "__main__":
    main()
