"""Tests for observability, SQLite trace persistence, metrics, isolation, and SSE."""

import asyncio
import json
from pathlib import Path

from fastapi.testclient import TestClient
import httpx

from testpilot.api.app import create_app
from testpilot.config import Settings
from testpilot.harness import AgentHarness
from testpilot.llm import FakeLLMClient
from testpilot.models import (
    AgentEventType,
    AgentRunStatus,
    LLMFinishReason,
    LLMResponse,
    TokenUsage,
    ToolCall,
)
from testpilot.observability import EventStreamBroker
from testpilot.persistence import SQLiteRunStore, SQLiteTraceStore
from testpilot.tools.demo_tools import build_demo_registry


def test_event_ordering_metrics_accuracy_and_sqlite_persistence(tmp_path: Path) -> None:
    """Traces preserve strict sequence order, survive restarts, and compute exact metrics."""
    db_file = tmp_path / "obs.db"
    fake_llm = FakeLLMClient(
        [
            # Step 1: 1 retry, returns invalid arguments -> VALIDATION_FAILED
            LLMResponse(
                tool_calls=[ToolCall(id="c1", name="add", arguments={"a": "bad", "b": 2})],
                finish_reason=LLMFinishReason.TOOL_CALLS,
                model="gemini-3.8-flash",
                usage=TokenUsage(input_tokens=40, output_tokens=10, total_tokens=50),
                duration_ms=25.0,
                retry_count=1,
            ),
            # Step 2: 2 valid tool calls
            LLMResponse(
                tool_calls=[
                    ToolCall(id="c2", name="add", arguments={"a": 10, "b": 20}),
                    ToolCall(id="c3", name="multiply", arguments={"a": 30, "b": 2}),
                ],
                finish_reason=LLMFinishReason.TOOL_CALLS,
                model="gemini-3.8-flash",
                usage=TokenUsage(input_tokens=60, output_tokens=15, total_tokens=75),
                duration_ms=30.0,
            ),
            # Step 3: final answer
            LLMResponse(
                text="Result is 60.",
                finish_reason=LLMFinishReason.STOP,
                model="gemini-3.8-flash",
                usage=TokenUsage(input_tokens=80, output_tokens=8, total_tokens=88),
                duration_ms=20.0,
            ),
        ]
    )

    async def _run() -> str:
        async with AgentHarness(
            settings=Settings(_env_file=None),
            tool_registry=build_demo_registry(),
            llm_client=fake_llm,
            db_path=db_file,
        ) as harness:
            res = await harness.run_objective(
                "Compute (10+20)*2",
                run_id="run_metrics_1",
            )
            assert res.state.status == AgentRunStatus.COMPLETED
            metrics = harness.get_metrics("run_metrics_1")
            assert metrics is not None
            assert metrics.llm_requests == 3
            assert metrics.llm_retries == 1
            assert metrics.tool_calls_total == 3
            assert metrics.tool_calls_succeeded == 2
            assert metrics.tool_calls_failed == 1
            assert metrics.tool_success_rate == round(2 / 3, 4)
            assert metrics.validation_errors == 1
            assert metrics.error_counts_by_code == {"INVALID_ARGUMENTS": 1}
            assert metrics.input_tokens == 180
            assert metrics.output_tokens == 33
            assert metrics.total_tokens == 213
            assert metrics.total_duration_ms is not None and metrics.total_duration_ms >= 0.0
            return res.state.run_id

    run_id = asyncio.run(_run())

    # Reopen from SQLite to verify persistence & strict sequence ordering
    reopened_traces = SQLiteTraceStore(db_file)
    try:
        events = reopened_traces.get_events(run_id)
        sequences = [e.sequence for e in events]
        assert sequences == list(range(1, len(events) + 1))
        types_seen = [e.event_type for e in events]
        assert AgentEventType.LLM_RETRIED in types_seen
        assert AgentEventType.VALIDATION_FAILED in types_seen
        assert types_seen[0] == AgentEventType.RUN_STARTED
        assert AgentEventType.RUN_FINISHED in types_seen
        # Incremental fetch
        tail = reopened_traces.get_events(run_id, after_sequence=len(events) - 2)
        assert len(tail) == 2
    finally:
        reopened_traces.close()


def test_session_isolation_and_rest_api_endpoints(tmp_path: Path) -> None:
    """Multiple runs stay isolated and FastAPI endpoints serve runs, traces, and metrics."""
    db_file = tmp_path / "api_obs.db"

    async def _run_two() -> None:
        async with AgentHarness(
            settings=Settings(_env_file=None),
            tool_registry=build_demo_registry(),
            llm_client=FakeLLMClient(
                [
                    LLMResponse(
                        text="Done 1",
                        finish_reason=LLMFinishReason.STOP,
                        model="gemini-3.8-flash",
                        usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15),
                    ),
                    LLMResponse(
                        text="Done 2",
                        finish_reason=LLMFinishReason.STOP,
                        model="gemini-3.8-flash",
                        usage=TokenUsage(input_tokens=20, output_tokens=5, total_tokens=25),
                    ),
                ]
            ),
            db_path=db_file,
        ) as harness:
            await harness.run_objective("Goal 1", run_id="run_iso_1")
            await harness.run_objective("Goal 2", run_id="run_iso_2")

    asyncio.run(_run_two())

    run_store = SQLiteRunStore(db_file)
    trace_store = SQLiteTraceStore(db_file)
    try:
        app = create_app(
            settings=Settings(_env_file=None, database_url=f"sqlite:///{db_file}"),
            run_store=run_store,
            trace_store=trace_store,
        )
        client = TestClient(app)

        runs_resp = client.get("/runs")
        assert runs_resp.status_code == 200
        assert {r["run_id"] for r in runs_resp.json()} == {"run_iso_1", "run_iso_2"}

        r1 = client.get("/runs/run_iso_1")
        assert r1.status_code == 200
        assert r1.json()["summary"] == "Done 1"

        t1 = client.get("/runs/run_iso_1/traces").json()
        t2 = client.get("/runs/run_iso_2/traces").json()
        assert all(ev["run_id"] == "run_iso_1" for ev in t1)
        assert all(ev["run_id"] == "run_iso_2" for ev in t2)

        m2 = client.get("/runs/run_iso_2/metrics")
        assert m2.status_code == 200
        assert m2.json()["total_tokens"] == 25

        assert client.get("/runs/missing/traces").status_code == 404
        assert client.get("/runs/missing/metrics").status_code == 404
    finally:
        run_store.close()
        trace_store.close()


def test_sse_streaming_live_and_disconnect_cleanup(tmp_path: Path) -> None:
    """SSE streams live events in real time and cleans up subscribers on disconnect."""
    db_file = tmp_path / "sse.db"
    broker = EventStreamBroker()
    run_store = SQLiteRunStore(db_file)
    trace_store = SQLiteTraceStore(db_file)

    async def _run() -> None:
        app = create_app(
            settings=Settings(_env_file=None, database_url=f"sqlite:///{db_file}"),
            run_store=run_store,
            trace_store=trace_store,
            stream_broker=broker,
        )

        # Slow fake LLM so the SSE client subscribes while the run is in progress
        class _DelayedLLM(FakeLLMClient):
            async def generate(self, **kwargs):  # type: ignore[override]
                await asyncio.sleep(0.05)
                return await super().generate(**kwargs)

        delayed_llm = _DelayedLLM(
            [
                LLMResponse(
                    tool_calls=[ToolCall(id="s1", name="add", arguments={"a": 2, "b": 3})],
                    finish_reason=LLMFinishReason.TOOL_CALLS,
                    model="gemini-3.8-flash",
                ),
                LLMResponse(
                    text="Streamed answer: 5",
                    finish_reason=LLMFinishReason.STOP,
                    model="gemini-3.8-flash",
                ),
            ]
        )

        async with AgentHarness(
            settings=Settings(_env_file=None),
            tool_registry=build_demo_registry(),
            llm_client=delayed_llm,
            db_path=db_file,
            stream_broker=broker,
        ) as harness:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                run_task = asyncio.create_task(
                    harness.run_objective("Stream 2+3", run_id="run_sse_1")
                )

                received_types: list[str] = []
                async with client.stream("GET", "/runs/run_sse_1/stream") as resp:
                    assert resp.status_code == 200
                    async for line in resp.aiter_lines():
                        if line.startswith("data: "):
                            payload = json.loads(line[len("data: ") :])
                            received_types.append(payload["event_type"])

                await run_task
                assert "run_started" in received_types
                assert "tool_call_completed" in received_types
                assert "run_finished" in received_types
                assert broker.subscriber_count("run_sse_1") == 0

            # Verify subscriber cleanup on early client disconnect
            sub_gen = broker.subscribe("run_early_dc")
            wait_task = asyncio.create_task(sub_gen.__anext__())
            await asyncio.sleep(0.02)
            assert broker.subscriber_count("run_early_dc") == 1
            wait_task.cancel()
            try:
                await wait_task
            except asyncio.CancelledError:
                pass
            await sub_gen.aclose()
            assert broker.subscriber_count("run_early_dc") == 0

    try:
        asyncio.run(_run())
    finally:
        run_store.close()
        trace_store.close()
