"""Tests for production API auth, rate limiting, spending caps, logging, and SPA serving."""

import asyncio
import logging
from pathlib import Path

from fastapi.testclient import TestClient
import httpx

from testpilot.api.app import create_app
from testpilot.config import Settings
from testpilot.llm import FakeLLMClient
from testpilot.models import LLMFinishReason, LLMResponse
from testpilot.observability.logging import SecretRedactingFilter


def test_api_auth_rate_limit_and_server_caps(tmp_path: Path) -> None:
    """Enforces API_AUTH_TOKEN, per-minute rate limit, and server-side budget caps."""
    settings = Settings(
        _env_file=None,
        database_url=f"sqlite:///{tmp_path / 'prod.db'}",
        api_auth_token="prod-secret-token",  # type: ignore[arg-type]
        api_rate_limit_per_minute=2,
        agent_max_steps=5,
        agent_run_timeout_seconds=60,
        agent_max_total_tokens=500,
    )
    app = create_app(
        settings=settings,
        llm_client_factory=lambda _s: FakeLLMClient(
            [
                LLMResponse(text="ok", finish_reason=LLMFinishReason.STOP, model="gemini-3.8-flash"),
                LLMResponse(text="ok", finish_reason=LLMFinishReason.STOP, model="gemini-3.8-flash"),
            ]
        ),
    )
    client = TestClient(app)

    # /health remains accessible without auth for platform health checks
    assert client.get("/health").status_code == 200

    payload = {
        "target_url": "http://127.0.0.1:8001",
        "objective": "Test caps",
        "max_steps": 50,
        "timeout_seconds": 600,
        "max_total_tokens": 50000,
    }
    assert client.post("/runs", json=payload).status_code == 401
    assert (
        client.post("/runs", json=payload, headers={"Authorization": "Bearer wrong"}).status_code
        == 403
    )

    headers = {"Authorization": "Bearer prod-secret-token"}
    r1 = client.post("/runs", json=payload, headers=headers)
    assert r1.status_code == 202
    run_id = r1.json()["run_id"]

    # Server-side caps clamp client-requested limits
    state = client.get(f"/runs/{run_id}").json()
    assert state["config"]["max_steps"] == 5
    assert state["config"]["timeout_seconds"] == 60
    assert state["config"]["max_total_tokens"] == 500

    assert client.post("/runs", json=payload, headers=headers).status_code == 202
    # 3rd request within 60s hits rate limit (429)
    assert client.post("/runs", json=payload, headers=headers).status_code == 429


def test_secret_redacting_log_filter() -> None:
    """SecretRedactingFilter scrubs API keys and bearer tokens from log records."""
    flt = SecretRedactingFilter()
    record = logging.LogRecord(
        name="testpilot",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Failed with key AIzaSySecretKey1234567890 and Bearer abcdefgh12345",
        args=(),
        exc_info=None,
    )
    assert flt.filter(record) is True
    assert "AIzaSySecretKey1234567890" not in str(record.msg)
    assert "abcdefgh12345" not in str(record.msg)


def test_spa_frontend_serving_when_dist_exists(tmp_path: Path) -> None:
    """FastAPI serves compiled frontend index.html at / when dist exists."""
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html><body>TestPilot UI</body></html>", encoding="utf-8")

    app = create_app(
        settings=Settings(_env_file=None, database_url="sqlite:///:memory:"),
        frontend_dist_dir=dist,
    )
    client = TestClient(app)
    root = client.get("/")
    assert root.status_code == 200
    assert "TestPilot UI" in root.text
    assert client.get("/health").status_code == 200


def test_anonymous_offline_demo_and_visitor_isolation(tmp_path: Path) -> None:
    """Visitors can use dashboard and offline_demo without a token, with strict visitor isolation."""
    settings = Settings(
        _env_file=None,
        database_url=f"sqlite:///{tmp_path / 'visitor_isolation.db'}",
        api_auth_token="prod-secret-token",  # type: ignore[arg-type]
        api_rate_limit_per_minute=20,
        agent_max_steps=25,
        agent_run_timeout_seconds=300,
    )
    app = create_app(
        settings=settings,
        llm_client_factory=lambda _s: FakeLLMClient(
            [
                LLMResponse(text="ok", finish_reason=LLMFinishReason.STOP, model="gemini-3.8-flash"),
                LLMResponse(text="ok", finish_reason=LLMFinishReason.STOP, model="gemini-3.8-flash"),
            ]
        ),
    )

    visitor_a = {"X-Visitor-Id": "visitor-a"}
    visitor_b = {"X-Visitor-Id": "visitor-b"}

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # Dashboard and run listing are open without API_AUTH_TOKEN
            assert (await client.get("/dashboard", headers=visitor_a)).status_code == 200
            assert (await client.get("/runs", headers=visitor_a)).json() == []

            # Live mode requires valid API_AUTH_TOKEN
            live_payload = {
                "target_url": "http://127.0.0.1:8001",
                "objective": "Test live auth",
                "mode": "live",
            }
            assert (
                await client.post("/runs", json=live_payload, headers=visitor_a)
            ).status_code == 401
            assert (
                await client.post(
                    "/runs",
                    json=live_payload,
                    headers={**visitor_a, "Authorization": "Bearer wrong-token"},
                )
            ).status_code == 403

            # Offline demo works without API_AUTH_TOKEN and clamps resource limits
            demo_payload = {
                "target_url": "http://127.0.0.1:8001",
                "objective": "Test offline demo",
                "max_steps": 25,
                "timeout_seconds": 300,
                "mode": "offline_demo",
            }
            demo_resp = await client.post("/runs", json=demo_payload, headers=visitor_a)
            assert demo_resp.status_code == 202
            run_id = demo_resp.json()["run_id"]

            state_resp = await client.get(f"/runs/{run_id}", headers=visitor_a)
            assert state_resp.status_code == 200
            assert state_resp.json()["config"]["max_steps"] <= 8
            assert state_resp.json()["config"]["timeout_seconds"] <= 60

            # Visitor A sees its own run in /runs and /dashboard
            assert [
                r["run_id"] for r in (await client.get("/runs", headers=visitor_a)).json()
            ] == [run_id]
            assert (await client.get("/dashboard", headers=visitor_a)).json()["total_runs"] == 1
            assert (
                await client.get(f"/runs/{run_id}/traces", headers=visitor_a)
            ).status_code == 200
            assert (
                await client.get(f"/runs/{run_id}/metrics", headers=visitor_a)
            ).status_code == 200

            # Visitor B cannot see Visitor A's run or access any of its resources
            assert (await client.get("/runs", headers=visitor_b)).json() == []
            assert (await client.get("/dashboard", headers=visitor_b)).json()["total_runs"] == 0
            assert (await client.get(f"/runs/{run_id}", headers=visitor_b)).status_code == 403
            assert (
                await client.get(f"/runs/{run_id}/traces", headers=visitor_b)
            ).status_code == 403
            assert (
                await client.get(f"/runs/{run_id}/metrics", headers=visitor_b)
            ).status_code == 403
            assert (
                await client.get(f"/runs/{run_id}/report", headers=visitor_b)
            ).status_code == 403
            assert (
                await client.post(f"/runs/{run_id}/cancel", headers=visitor_b)
            ).status_code == 403
            assert (
                await client.get(f"/runs/{run_id}/stream?visitor_id=visitor-b")
            ).status_code == 403
            assert (
                await client.get(f"/runs/{run_id}/screenshots/shot.png?visitor_id=visitor-b")
            ).status_code == 403

            # Cancel offline demo run and verify Visitor A's persisted report is accessible
            await client.post(f"/runs/{run_id}/cancel", headers=visitor_a)
            for _ in range(80):
                st = (await client.get(f"/runs/{run_id}", headers=visitor_a)).json()["status"]
                if st in {"completed", "failed", "cancelled"}:
                    break
                await asyncio.sleep(0.05)
            assert (
                await client.get(f"/runs/{run_id}/report", headers=visitor_a)
            ).status_code == 200

    asyncio.run(_run())
