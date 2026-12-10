"""Structured QA report generation combining verification, coverage, and metrics."""

from typing import Any, Sequence

from testpilot.evaluation.models import (
    BugFinding,
    BugVerificationStatus,
    QAReport,
)
from testpilot.evaluation.store import SQLiteQAReportStore
from testpilot.evaluation.verifier import BugVerifier
from testpilot.models import AgentRunState, AgentRunStatus, RunMetrics


def _extract_pages_visited(state: AgentRunState) -> list[str]:
    pages: list[str] = []
    for res in state.tool_results:
        if res.success and res.tool_name in {"navigate", "inspect_page", "click"}:
            if isinstance(res.output, dict):
                url = res.output.get("url")
                if isinstance(url, str) and url and url not in pages:
                    pages.append(url)
    return pages


def generate_qa_report(
    run_id: str,
    *,
    state: AgentRunState,
    metrics: RunMetrics | None,
    store: SQLiteQAReportStore,
    expected_features: Sequence[str] = (),
    verifier: BugVerifier | None = None,
) -> QAReport:
    """Verify all findings for `run_id`, persist statuses, and build a `QAReport`."""
    active_verifier = verifier or BugVerifier()
    evidence_items = store.list_evidence(run_id)
    findings = store.list_findings(run_id)

    verified_bugs: list[BugFinding] = []
    unverified_findings: list[BugFinding] = []

    for finding in findings:
        checked = active_verifier.verify_finding(
            finding,
            state=state,
            evidence_items=evidence_items,
        )
        store.update_finding(checked)
        if checked.status == BugVerificationStatus.VERIFIED:
            verified_bugs.append(checked)
        else:
            unverified_findings.append(checked)

    passed_checks = store.list_passed_checks(run_id)
    passed_tests = [c.feature for c in passed_checks]

    covered_text = " ".join(
        [
            *(f.lower() for f in passed_tests),
            *(b.title.lower() for b in verified_bugs),
            *(u.title.lower() for u in unverified_findings),
        ]
    )
    untested_features = [
        feat for feat in expected_features if feat.lower() not in covered_text
    ]

    pages_visited = _extract_pages_visited(state)
    tools_used = sorted({c.name for c in state.tool_calls})
    coverage: dict[str, Any] = {
        "pages_visited": pages_visited,
        "pages_visited_count": len(pages_visited),
        "tools_used": tools_used,
        "total_findings": len(findings),
        "verified_count": len(verified_bugs),
        "unverified_count": len(unverified_findings),
        "passed_count": len(passed_tests),
        "untested_count": len(untested_features),
        "evidence_count": len(evidence_items),
        "partial_report": state.status != AgentRunStatus.COMPLETED,
        "termination_reason": state.error,
    }

    report = QAReport(
        run_id=run_id,
        target_url=str(state.target_url) if state.target_url else (pages_visited[0] if pages_visited else None),
        verified_bugs=verified_bugs,
        unverified_findings=unverified_findings,
        passed_tests=passed_tests,
        untested_features=untested_features,
        testing_coverage=coverage,
        metrics=metrics,
    )
    store.save_report(report)
    return report
