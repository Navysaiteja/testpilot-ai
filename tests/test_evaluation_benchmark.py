"""Tests for the repeatable Agent & Harness Evaluation framework and /evaluation API."""

import asyncio
from pathlib import Path

from fastapi.testclient import TestClient

from testpilot.api.app import create_app
from testpilot.config import Settings
from testpilot.evaluation import (
    BugFinding,
    BugSeverity,
    BugVerificationStatus,
    QAReport,
    run_harness_evaluation,
    score_report_against_ground_truth,
)
from testpilot.models import AgentRunStatus, RunMetrics


def test_score_report_against_ground_truth_separates_verified_and_false_positives() -> None:
    """Enhanced scoring ignores unverified claims while baseline counts them as false positives."""
    report = QAReport(
        run_id="r_eval",
        verified_bugs=[
            BugFinding(
                run_id="r_eval",
                title="Product search for 'discount' returns HTTP 500",
                severity=BugSeverity.HIGH,
                affected_page="http://127.0.0.1:8001/",
                expected_behavior="Returns items",
                actual_behavior="HTTP 500",
                reproduction_steps=["Search discount"],
                status=BugVerificationStatus.VERIFIED,
            )
        ],
        unverified_findings=[
            BugFinding(
                run_id="r_eval",
                title="Hallucinated footer bug",
                severity=BugSeverity.LOW,
                affected_page="http://127.0.0.1:8001/",
                expected_behavior="2026",
                actual_behavior="2020",
                reproduction_steps=["Check footer"],
                status=BugVerificationStatus.UNABLE_TO_VERIFY,
            )
        ],
        untested_features=["Mobile Responsiveness"],
        metrics=RunMetrics(run_id="r_eval", status=AgentRunStatus.COMPLETED, total_tokens=100),
    )

    enhanced = score_report_against_ground_truth(
        report,
        trial_index=1,
        run_status=AgentRunStatus.COMPLETED,
        duration_ms=50.0,
        use_verified_only=True,
    )
    baseline = score_report_against_ground_truth(
        report,
        trial_index=1,
        run_status=AgentRunStatus.COMPLETED,
        duration_ms=50.0,
        use_verified_only=False,
    )

    assert enhanced.true_positives == 1
    assert enhanced.false_positives == 0
    assert enhanced.precision == 1.0
    assert baseline.false_positives == 1
    assert baseline.precision == 0.5


def test_harness_evaluation_suite_passes_all_checks() -> None:
    """All 9 Harness Evaluation reliability/security checks pass deterministically."""
    summary = asyncio.run(run_harness_evaluation())
    assert summary.total_checks == 9
    assert summary.passed_checks == 9
    assert summary.pass_rate == 1.0


def test_get_evaluation_endpoint(tmp_path: Path) -> None:
    """GET /evaluation serves saved benchmark JSON and returns 404 when absent."""
    missing_app = create_app(
        settings=Settings(_env_file=None, database_url="sqlite:///:memory:"),
        evaluation_results_path=tmp_path / "missing.json",
    )
    assert TestClient(missing_app).get("/evaluation").status_code == 404

    real_path = Path("benchmarks/evaluation_results.json")
    if real_path.is_file():
        ok_app = create_app(
            settings=Settings(_env_file=None, database_url="sqlite:///:memory:"),
            evaluation_results_path=real_path,
        )
        resp = TestClient(ok_app).get("/evaluation")
        assert resp.status_code == 200
        body = resp.json()
        assert body["ground_truth_bug_count"] == 4
        assert body["harness_evaluation"]["passed_checks"] == 9
