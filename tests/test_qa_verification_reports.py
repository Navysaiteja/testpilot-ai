"""Tests for bug verification, false positives, duplicate prevention, reports, and auth."""

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
import socket
import threading
from typing import AsyncIterator

from fastapi.testclient import TestClient
import uvicorn

from testpilot.api.app import create_app
from testpilot.browser import (
    BrowserSecurityPolicy,
    BrowserSession,
    build_qa_system_prompt,
    register_browser_tools,
)
from testpilot.config import Settings
from testpilot.demo_site import demo_site_app
from testpilot.evaluation import (
    BugFinding,
    BugSeverity,
    BugVerificationStatus,
    BugVerifier,
    EvidenceItem,
    EvidenceType,
    QAReport,
    SQLiteQAReportStore,
    generate_qa_report,
    register_qa_tools,
)
from testpilot.harness import AgentHarness
from testpilot.llm import FakeLLMClient
from testpilot.models import (
    AgentRunState,
    AgentRunStatus,
    LLMFinishReason,
    LLMResponse,
    TokenUsage,
    ToolCall,
    ToolExecutionResult,
)
from testpilot.persistence import SQLiteRunStore, SQLiteTraceStore
from testpilot.tools import ExecutionPolicy, ToolRegistry


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@asynccontextmanager
async def _local_demo_server() -> AsyncIterator[str]:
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


def test_false_positive_and_missing_evidence_are_unable_to_verify() -> None:
    """Claims without corroborated tool evidence are classified UNABLE_TO_VERIFY."""
    verifier = BugVerifier()
    state = AgentRunState(
        run_id="run_fp",
        objective="Check site",
        status=AgentRunStatus.COMPLETED,
        tool_results=[
            ToolExecutionResult(
                tool_call_id="c1",
                tool_name="get_console_errors",
                success=True,
                output=[],  # No console errors actually occurred!
            )
        ],
    )

    # 1. Missing evidence IDs altogether
    no_ev = BugFinding(
        run_id="run_fp",
        title="Checkout crashes",
        affected_page="http://127.0.0.1/checkout",
        expected_behavior="Checkout works",
        actual_behavior="Crashes",
        reproduction_steps=["Open checkout"],
        evidence_ids=[],
    )
    res_no_ev = verifier.verify_finding(no_ev, state=state, evidence_items=[])
    assert res_no_ev.status == BugVerificationStatus.UNABLE_TO_VERIFY

    # 2. Hallucinated console error evidence not corroborated by tool_results
    fake_ev = EvidenceItem(
        run_id="run_fp",
        evidence_type=EvidenceType.CONSOLE_ERROR,
        summary="Claimed TypeError",
    )
    hallucinated = BugFinding(
        run_id="run_fp",
        title="Fake console crash",
        affected_page="http://127.0.0.1/",
        expected_behavior="No error",
        actual_behavior="TypeError",
        reproduction_steps=["Open home"],
        evidence_ids=[fake_ev.evidence_id],
    )
    res_fake = verifier.verify_finding(hallucinated, state=state, evidence_items=[fake_ev])
    assert res_fake.status == BugVerificationStatus.UNABLE_TO_VERIFY
    assert "no console errors observed" in (res_fake.verification_notes or "").lower()

    # 3. Screenshot of a healthy page with zero defect signals is NOT enough to verify a bug
    shot_state = AgentRunState(
        run_id="run_healthy_shot",
        objective="Check healthy page",
        status=AgentRunStatus.COMPLETED,
        tool_results=[
            ToolExecutionResult(
                tool_call_id="s1",
                tool_name="screenshot",
                success=True,
                output={"path": "/tmp/home.png"},
            ),
            ToolExecutionResult(
                tool_call_id="s2",
                tool_name="get_console_errors",
                success=True,
                output=[],
            ),
        ],
    )
    shot_ev = EvidenceItem(
        run_id="run_healthy_shot",
        evidence_type=EvidenceType.SCREENSHOT,
        summary="Home screenshot",
        data={"screenshot_path": "/tmp/home.png"},
    )
    shot_bug = BugFinding(
        run_id="run_healthy_shot",
        title="Hallucinated layout bug on healthy page",
        affected_page="http://127.0.0.1/",
        expected_behavior="Works",
        actual_behavior="Broken",
        reproduction_steps=["Open home"],
        evidence_ids=[shot_ev.evidence_id],
    )
    res_shot = verifier.verify_finding(shot_bug, state=shot_state, evidence_items=[shot_ev])
    assert res_shot.status == BugVerificationStatus.UNABLE_TO_VERIFY
    assert "no defect signal" in (res_shot.verification_notes or "").lower()


def test_duplicate_bug_prevention_and_sqlite_persistence(tmp_path: Path) -> None:
    """Duplicate findings merge evidence instead of creating duplicate rows."""
    db_file = tmp_path / "qa_dup.db"
    store = SQLiteQAReportStore(db_file)
    try:
        f1 = BugFinding(
            run_id="run_dup",
            title="Search returns 500 on discount!",
            severity=BugSeverity.HIGH,
            affected_page="http://127.0.0.1:8000/",
            expected_behavior="Returns matching products",
            actual_behavior="HTTP 500",
            reproduction_steps=["Search 'discount'"],
            evidence_ids=["ev_1"],
        )
        f2 = BugFinding(
            run_id="run_dup",
            title="search returns 500 on discount",
            severity=BugSeverity.HIGH,
            affected_page="http://127.0.0.1:8000",
            expected_behavior="Returns matching products",
            actual_behavior="HTTP 500",
            reproduction_steps=["Search 'discount'"],
            evidence_ids=["ev_2"],
            reproduced=True,
        )
        stored_1, dup_1 = store.record_finding(f1)
        stored_2, dup_2 = store.record_finding(f2)

        assert dup_1 is False
        assert dup_2 is True
        assert stored_2.bug_id == stored_1.bug_id
        assert stored_2.evidence_ids == ["ev_1", "ev_2"]
        assert stored_2.reproduced is True
    finally:
        store.close()

    # Verify persisted across restart
    reopened = SQLiteQAReportStore(db_file)
    try:
        findings = reopened.list_findings("run_dup")
        assert len(findings) == 1
        assert findings[0].evidence_ids == ["ev_1", "ev_2"]
    finally:
        reopened.close()


def test_end_to_end_bug_verification_report_and_authorized_api(tmp_path: Path) -> None:
    """Runs Playwright QA, verifies real bugs, rejects false positives, and enforces API auth."""
    db_file = tmp_path / "e2e_qa.db"
    shots_dir = tmp_path / "shots"

    async def _run() -> tuple[str, QAReport, str]:
        async with _local_demo_server() as base_url:
            policy = BrowserSecurityPolicy(allowed_origins=[base_url])
            qa_store = SQLiteQAReportStore(db_file)
            run_id = "run_qa_e2e"

            # Verify prompt does not reveal known bugs
            prompt = build_qa_system_prompt(base_url)
            assert "discount" not in prompt.lower()
            assert "add-to-cart-2" not in prompt.lower()

            async with BrowserSession(
                security_policy=policy,
                screenshot_dir=shots_dir,
            ) as session:
                registry = ToolRegistry()
                register_browser_tools(registry, session)
                register_qa_tools(registry, qa_store, run_id)

                # Scripted exploration hitting: working add-to-cart, real 500 search bug,
                # real screenshot, and one uncorroborated false positive claim.
                class _EvidenceAwareFakeLLM(FakeLLMClient):
                    async def generate(self, **kwargs):  # type: ignore[override]
                        resp = await super().generate(**kwargs)
                        if resp.tool_calls and resp.tool_calls[0].id == "q9":
                            msgs = kwargs["messages"]
                            ev_id = msgs[-1].tool_results[0].output["evidence_id"]
                            updated_first = resp.tool_calls[0].model_copy(
                                update={
                                    "arguments": {
                                        **resp.tool_calls[0].arguments,
                                        "evidence_ids": [ev_id],
                                    }
                                }
                            )
                            return resp.model_copy(
                                update={"tool_calls": [updated_first, *resp.tool_calls[1:]]}
                            )
                        return resp

                fake_llm = _EvidenceAwareFakeLLM(
                    [
                        LLMResponse(
                            tool_calls=[
                                ToolCall(id="q1", name="navigate", arguments={"url": base_url})
                            ],
                            finish_reason=LLMFinishReason.TOOL_CALLS,
                            model="gemini-3.8-flash",
                            usage=TokenUsage(input_tokens=40, output_tokens=10, total_tokens=50),
                        ),
                        LLMResponse(
                            tool_calls=[
                                ToolCall(
                                    id="q2",
                                    name="click",
                                    arguments={"selector": "#add-to-cart-1"},
                                ),
                                ToolCall(
                                    id="q3",
                                    name="record_passed_check",
                                    arguments={
                                        "feature": "Add Wireless Headphones to Cart",
                                        "notes": "Cart count updated without errors.",
                                    },
                                ),
                            ],
                            finish_reason=LLMFinishReason.TOOL_CALLS,
                            model="gemini-3.8-flash",
                            usage=TokenUsage(input_tokens=60, output_tokens=15, total_tokens=75),
                        ),
                        LLMResponse(
                            tool_calls=[
                                ToolCall(
                                    id="q4",
                                    name="fill",
                                    arguments={"selector": "#search-input", "value": "discount"},
                                ),
                                ToolCall(
                                    id="q5",
                                    name="click",
                                    arguments={"selector": "#search-btn"},
                                ),
                                ToolCall(
                                    id="q6",
                                    name="get_network_errors",
                                    arguments={},
                                ),
                                ToolCall(
                                    id="q7",
                                    name="screenshot",
                                    arguments={"label": "search_500"},
                                ),
                            ],
                            finish_reason=LLMFinishReason.TOOL_CALLS,
                            model="gemini-3.8-flash",
                            usage=TokenUsage(input_tokens=80, output_tokens=20, total_tokens=100),
                        ),
                        LLMResponse(
                            tool_calls=[
                                ToolCall(
                                    id="q8",
                                    name="collect_evidence",
                                    arguments={
                                        "evidence_type": "network_error",
                                        "summary": "GET /api/search?q=discount returned HTTP 500",
                                        "url": base_url,
                                    },
                                ),
                            ],
                            finish_reason=LLMFinishReason.TOOL_CALLS,
                            model="gemini-3.8-flash",
                            usage=TokenUsage(input_tokens=90, output_tokens=15, total_tokens=105),
                        ),
                        LLMResponse(
                            tool_calls=[
                                # Real bug linked to recorded network_error evidence
                                ToolCall(
                                    id="q9",
                                    name="record_suspected_bug",
                                    arguments={
                                        "title": "Search for 'discount' fails with HTTP 500",
                                        "severity": "high",
                                        "affected_page": base_url,
                                        "expected_behavior": "Search returns matching items or empty list",
                                        "actual_behavior": "Backend returns HTTP 500",
                                        "reproduction_steps": [
                                            "Enter 'discount' in #search-input",
                                            "Click #search-btn",
                                        ],
                                        "evidence_ids": [],  # populated dynamically from collect_evidence output
                                        "reproduced": True,
                                    },
                                ),
                                # False positive with no evidence
                                ToolCall(
                                    id="q10",
                                    name="record_suspected_bug",
                                    arguments={
                                        "title": "Footer copyright year is wrong",
                                        "severity": "low",
                                        "affected_page": base_url,
                                        "expected_behavior": "2026",
                                        "actual_behavior": "2020",
                                        "reproduction_steps": ["Scroll to footer"],
                                        "evidence_ids": [],
                                    },
                                ),
                            ],
                            finish_reason=LLMFinishReason.TOOL_CALLS,
                            model="gemini-3.8-flash",
                            usage=TokenUsage(input_tokens=100, output_tokens=20, total_tokens=120),
                        ),
                        LLMResponse(
                            text="QA exploration complete.",
                            finish_reason=LLMFinishReason.STOP,
                            model="gemini-3.8-flash",
                            usage=TokenUsage(input_tokens=110, output_tokens=10, total_tokens=120),
                        ),
                    ]
                )

                async with AgentHarness(
                    settings=Settings(_env_file=None),
                    tool_registry=registry,
                    llm_client=fake_llm,
                    execution_policy=ExecutionPolicy(allow_state_changing=True),
                    db_path=db_file,
                ) as harness:
                    res = await harness.run_objective(
                        f"Audit {base_url}",
                        run_id=run_id,
                        system_instruction=prompt,
                        post_run_hook=lambda st, met: generate_qa_report(
                            st.run_id,
                            state=st,
                            metrics=met,
                            store=qa_store,
                            expected_features=[
                                "Add Wireless Headphones to Cart",
                                "Search",
                                "Mobile Responsiveness",
                            ],
                        ),
                    )
                    report: QAReport = res.verification_output
                    shot_name = Path(res.state.tool_results[6].output["path"]).name
                    qa_store.close()
                    return run_id, report, shot_name

    run_id, report, shot_name = asyncio.run(_run())

    assert len(report.verified_bugs) == 1
    assert report.verified_bugs[0].title == "Search for 'discount' fails with HTTP 500"
    assert len(report.unverified_findings) == 1
    assert report.unverified_findings[0].status == BugVerificationStatus.UNABLE_TO_VERIFY
    assert report.passed_tests == ["Add Wireless Headphones to Cart"]
    assert report.untested_features == ["Mobile Responsiveness"]
    assert report.metrics is not None and report.metrics.total_tokens == 570

    # Verify API authorization & cross-session screenshot isolation
    run_store = SQLiteRunStore(db_file)
    trace_store = SQLiteTraceStore(db_file)
    qa_store_api = SQLiteQAReportStore(db_file)
    try:
        app = create_app(
            settings=Settings(_env_file=None, database_url=f"sqlite:///{db_file}"),
            run_store=run_store,
            trace_store=trace_store,
            qa_store=qa_store_api,
            session_tokens={run_id: "secret-run-token", "other_run": "other-token"},
        )
        client = TestClient(app)

        # Missing or wrong token rejected
        assert client.get(f"/runs/{run_id}/report").status_code == 401
        assert (
            client.get(
                f"/runs/{run_id}/report", headers={"X-Session-Token": "wrong"}
            ).status_code
            == 403
        )
        assert (
            client.get(
                f"/runs/{run_id}/screenshots/{shot_name}",
                headers={"X-Session-Token": "wrong"},
            ).status_code
            == 403
        )

        # Authorized access succeeds
        rep_resp = client.get(
            f"/runs/{run_id}/report", headers={"X-Session-Token": "secret-run-token"}
        )
        assert rep_resp.status_code == 200
        assert len(rep_resp.json()["verified_bugs"]) == 1

        shot_resp = client.get(
            f"/runs/{run_id}/screenshots/{shot_name}",
            headers={"X-Session-Token": "secret-run-token"},
        )
        assert shot_resp.status_code == 200
        assert shot_resp.headers["content-type"] == "image/png"

        # Cross-run screenshot access denied even with other_run's own valid token
        assert (
            client.get(
                f"/runs/other_run/screenshots/{shot_name}",
                headers={"X-Session-Token": "other-token"},
            ).status_code
            == 404
        )
    finally:
        run_store.close()
        trace_store.close()
        qa_store_api.close()
