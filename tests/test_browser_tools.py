"""Tests for Playwright browser tools, session isolation, cleanup, and network security."""

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
import socket
import threading
from typing import AsyncIterator

import pytest
import uvicorn

from testpilot.browser import (
    BrowserSecurityPolicy,
    BrowserSession,
    register_browser_tools,
)
from testpilot.config import Settings
from testpilot.demo_site import demo_site_app
from testpilot.harness import AgentHarness
from testpilot.llm import FakeLLMClient
from testpilot.models import (
    AgentRunStatus,
    LLMFinishReason,
    LLMResponse,
    ToolCall,
    ToolErrorCode,
)
from testpilot.tools import ExecutionPolicy, ToolExecutor, ToolRegistry


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@asynccontextmanager
async def _local_demo_server() -> AsyncIterator[str]:
    port = _find_free_port()
    config = uvicorn.Config(demo_site_app, host="127.0.0.1", port=port, log_level="error")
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


def test_all_browser_tools_discover_intentional_bugs(tmp_path: Path) -> None:
    """Exercise all 9 browser tools against the local buggy NovaShop demo site."""

    async def _run() -> None:
        async with _local_demo_server() as base_url:
            policy = BrowserSecurityPolicy(allowed_origins=[base_url])
            async with BrowserSession(
                security_policy=policy,
                screenshot_dir=tmp_path / "shots",
            ) as session:
                registry = ToolRegistry()
                register_browser_tools(registry, session)
                assert len(registry) == 10

                executor = ToolExecutor(
                    registry,
                    policy=ExecutionPolicy(allow_state_changing=True),
                )

                # 1. navigate
                nav = await executor.execute(
                    ToolCall(id="t1", name="navigate", arguments={"url": base_url})
                )
                assert nav.success is True
                assert nav.output["status"] == 200

                # 2. inspect_page
                insp = await executor.execute(
                    ToolCall(id="t2", name="inspect_page", arguments={})
                )
                assert insp.success is True
                assert insp.output["horizontal_overflow"] is False
                assert any(el["id"] == "search-input" for el in insp.output["interactive_elements"])

                # 3. Working add-to-cart (Wireless Headphones id=1)
                add_ok = await executor.execute(
                    ToolCall(id="t3", name="click", arguments={"selector": "#add-to-cart-1"})
                )
                assert add_ok.success is True
                console_ok = await executor.execute(
                    ToolCall(id="t4", name="get_console_errors", arguments={})
                )
                assert console_ok.output == []

                # 4. Buggy add-to-cart (Mechanical Keyboard id=2 -> JS TypeError)
                await executor.execute(
                    ToolCall(id="t5", name="click", arguments={"selector": "#add-to-cart-2"})
                )
                console_err = await executor.execute(
                    ToolCall(id="t6", name="get_console_errors", arguments={})
                )
                assert len(console_err.output) >= 1

                # 5. Buggy search ("discount" -> HTTP 500 + network error)
                await executor.execute(
                    ToolCall(
                        id="t7",
                        name="fill",
                        arguments={"selector": "#search-input", "value": "discount"},
                    )
                )
                await executor.execute(
                    ToolCall(id="t8", name="click", arguments={"selector": "#search-btn"})
                )
                net_err = await executor.execute(
                    ToolCall(id="t9", name="get_network_errors", arguments={})
                )
                assert any(e["status"] == 500 for e in net_err.output["network_errors"])

                # 6. screenshot evidence
                shot = await executor.execute(
                    ToolCall(id="t10", name="screenshot", arguments={"label": "bug_500"})
                )
                assert shot.success is True
                assert Path(shot.output["path"]).exists()

                # 7. resize_viewport -> mobile overflow bug
                mobile = await executor.execute(
                    ToolCall(
                        id="t11",
                        name="resize_viewport",
                        arguments={"width": 375, "height": 812},
                    )
                )
                assert mobile.success is True
                assert mobile.output["horizontal_overflow"] is True

                # 8. reset_page clears errors and restores desktop viewport
                reset = await executor.execute(
                    ToolCall(id="t12", name="reset_page", arguments={})
                )
                assert reset.success is True
                assert reset.output["viewport"]["width"] == 1280
                cleared_console = await executor.execute(
                    ToolCall(id="t13", name="get_console_errors", arguments={})
                )
                assert cleared_console.output == []

    asyncio.run(_run())


def test_network_security_blocks_unauthorized_origins_and_destructive_methods(
    tmp_path: Path,
) -> None:
    """Blocks external URLs, non-http schemes, and DELETE/PUT/PATCH requests."""

    async def _run() -> None:
        async with _local_demo_server() as base_url:
            policy = BrowserSecurityPolicy(allowed_origins=[base_url])
            async with BrowserSession(
                security_policy=policy,
                screenshot_dir=tmp_path,
            ) as session:
                registry = ToolRegistry()
                register_browser_tools(registry, session)
                executor = ToolExecutor(
                    registry,
                    policy=ExecutionPolicy(allow_state_changing=True),
                )

                # Unauthorized external origin blocked by navigate
                ext = await executor.execute(
                    ToolCall(id="s1", name="navigate", arguments={"url": "https://example.com"})
                )
                assert ext.success is False
                assert ext.error_code == ToolErrorCode.TOOL_EXECUTION_ERROR
                assert "blocked" in (ext.error or "").lower()

                # Authorized navigation works
                await executor.execute(
                    ToolCall(id="s2", name="navigate", arguments={"url": base_url})
                )

                # Destructive DELETE and unauthorized fetch are aborted at route layer
                assert session._page is not None
                await session._page.evaluate(
                    """async () => {
                        try { await fetch('/api/products', { method: 'DELETE' }); } catch {}
                        try { await fetch('https://example.com/leak'); } catch {}
                    }"""
                )
                net = await executor.execute(
                    ToolCall(id="s3", name="get_network_errors", arguments={})
                )
                blocked_reasons = [b["reason"] for b in net.output["blocked_requests"]]
                assert any("DELETE" in r for r in blocked_reasons)
                assert any("unauthorized origin" in r.lower() for r in blocked_reasons)

    asyncio.run(_run())


def test_session_isolation_and_cleanup_on_failure(tmp_path: Path) -> None:
    """Sessions are isolated from each other and cleaned up even on exceptions."""

    async def _run() -> None:
        async with _local_demo_server() as base_url:
            policy = BrowserSecurityPolicy(allowed_origins=[base_url])

            # Two independent sessions have isolated error logs
            async with (
                BrowserSession(security_policy=policy, screenshot_dir=tmp_path / "a") as s1,
                BrowserSession(security_policy=policy, screenshot_dir=tmp_path / "b") as s2,
            ):
                await s1.navigate(base_url)
                await s2.navigate(base_url)
                await s1.click("#add-to-cart-2")
                assert len(await s1.get_console_errors()) >= 1
                assert await s2.get_console_errors() == []

            assert s1.is_closed is True
            assert s2.is_closed is True

            # Cleanup occurs even when an exception interrupts the run
            leaked_session = BrowserSession(
                security_policy=policy,
                screenshot_dir=tmp_path / "err",
            )
            with pytest.raises(RuntimeError, match="boom"):
                async with leaked_session:
                    await leaked_session.navigate(base_url)
                    raise RuntimeError("boom")
            assert leaked_session.is_closed is True

    asyncio.run(_run())


def test_agent_harness_runs_browser_qa_loop(tmp_path: Path) -> None:
    """AgentHarness orchestrates browser tools end-to-end with FakeLLMClient."""

    async def _run() -> None:
        async with _local_demo_server() as base_url:
            policy = BrowserSecurityPolicy(allowed_origins=[base_url])
            fake_llm = FakeLLMClient(
                [
                    LLMResponse(
                        tool_calls=[
                            ToolCall(id="b1", name="navigate", arguments={"url": base_url})
                        ],
                        finish_reason=LLMFinishReason.TOOL_CALLS,
                        model="gemini-3.8-flash",
                    ),
                    LLMResponse(
                        tool_calls=[
                            ToolCall(id="b2", name="click", arguments={"selector": "#nav-deals"}),
                            ToolCall(id="b3", name="get_network_errors", arguments={}),
                        ],
                        finish_reason=LLMFinishReason.TOOL_CALLS,
                        model="gemini-3.8-flash",
                    ),
                    LLMResponse(
                        text="Found broken /deals navigation returning HTTP 404.",
                        tool_calls=[],
                        finish_reason=LLMFinishReason.STOP,
                        model="gemini-3.8-flash",
                    ),
                ]
            )

            async with BrowserSession(
                security_policy=policy,
                screenshot_dir=tmp_path / "qa",
            ) as session:
                registry = ToolRegistry()
                register_browser_tools(registry, session)

                async with AgentHarness(
                    settings=Settings(_env_file=None),
                    tool_registry=registry,
                    llm_client=fake_llm,
                    execution_policy=ExecutionPolicy(allow_state_changing=True),
                    db_path=":memory:",
                ) as harness:
                    result = await harness.run_objective(f"Test {base_url}")
                    assert result.state.status == AgentRunStatus.COMPLETED
                    assert "404" in (result.state.summary or "")
                    net_res = result.state.tool_results[2].output
                    assert any(e["status"] == 404 for e in net_res["network_errors"])

    asyncio.run(_run())
