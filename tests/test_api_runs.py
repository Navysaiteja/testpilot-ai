"""Tests for POST /runs, POST /runs/{id}/cancel, GET /dashboard, and SSE resume."""

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
import socket
import threading
from typing import AsyncIterator

from fastapi.testclient import TestClient
import httpx
import uvicorn

from testpilot.api.app import create_app
from testpilot.config import Settings
from testpilot.demo_site import demo_site_app
from testpilot.llm import FakeLLMClient
from testpilot.models import LLMFinishReason, LLMResponse, TokenUsage, ToolCall
from testpilot.persistence import SQLiteRunStore, SQLiteTraceStore
from testpilot.evaluation import SQLiteQAReportStore


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@asynccontextmanager
async def _demo_site() -> AsyncIterator[str]:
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


def test_start_run_dashboard_and_ssrf_validation(tmp_path: Path) -> None:
    """POST /runs rejects SSRF URLs, runs QA with Playwright, and populates /dashboard."""
    db_file = tmp_path / "api_runs.db"

    async def _run() -> None:
        async with _demo_site() as base_url:
            run_store = SQLiteRunStore(db_file)
            trace_store = SQLiteTraceStore(db_file)
            qa_store = SQLiteQAReportStore(db_file)
            try:
                app = create_app(
                    settings=Settings(_env_file=None, database_url=f"sqlite:///{db_file}"),
                    run_store=run_store,
                    trace_store=trace_store,
                    qa_store=qa_store,
                    llm_client_factory=lambda _s: FakeLLMClient(
                        [
                            LLMResponse(
                                tool_calls=[
                                    ToolCall(id="a1", name="navigate", arguments={"url": base_url})
                                ],
                                finish_reason=LLMFinishReason.TOOL_CALLS,
                                model="gemini-3.8-flash",
                                usage=TokenUsage(input_tokens=20, output_tokens=5, total_tokens=25),
                            ),
                            LLMResponse(
                                text="Completed basic check.",
                                finish_reason=LLMFinishReason.STOP,
                                model="gemini-3.8-flash",
                                usage=TokenUsage(input_tokens=30, output_tokens=5, total_tokens=35),
                            ),
                        ]
                    ),
                )

                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                    # SSRF URL rejected with 400
                    bad = await client.post(
                        "/runs",
                        json={"target_url": "http://169.254.169.254/latest", "objective": "SSRF"},
                    )
                    assert bad.status_code == 400

                    # Valid run starts and completes
                    resp = await client.post(
                        "/runs",
                        json={"target_url": base_url, "objective": "Smoke test"},
                    )
                    assert resp.status_code == 202
                    run_id = resp.json()["run_id"]

                    for _ in range(80):
                        st = await client.get(f"/runs/{run_id}")
                        if st.json()["status"] == "completed":
                            break
                        await asyncio.sleep(0.05)

                    final_state = (await client.get(f"/runs/{run_id}")).json()
                    assert final_state["status"] == "completed"

                    dash = (await client.get("/dashboard")).json()
                    assert dash["total_runs"] == 1
                    assert dash["completed_runs"] == 1
                    assert dash["avg_tool_success_rate"] == 1.0

                    rep = await client.get(f"/runs/{run_id}/report")
                    assert rep.status_code == 200

                    # Offline demo mode runs real Playwright + generates verified report without Gemini
                    demo_resp = await client.post(
                        "/runs",
                        json={
                            "target_url": base_url,
                            "objective": "Offline demo check",
                            "mode": "offline_demo",
                        },
                    )
                    assert demo_resp.status_code == 202
                    demo_id = demo_resp.json()["run_id"]
                    for _ in range(100):
                        st = await client.get(f"/runs/{demo_id}")
                        if st.json()["status"] == "completed":
                            break
                        await asyncio.sleep(0.05)
                    demo_rep = (await client.get(f"/runs/{demo_id}/report")).json()
                    assert len(demo_rep["verified_bugs"]) == 1
            finally:
                run_store.close()
                trace_store.close()
                qa_store.close()

    asyncio.run(_run())
