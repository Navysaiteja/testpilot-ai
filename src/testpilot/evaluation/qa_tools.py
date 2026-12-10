"""QA tools for collecting evidence, recording suspected bugs, and logging passed checks."""

from typing import Any

from pydantic import Field

from testpilot.evaluation.models import (
    BugFinding,
    BugSeverity,
    BugVerificationStatus,
    EvidenceItem,
    EvidenceType,
    PassedCheck,
)
from testpilot.evaluation.store import SQLiteQAReportStore
from testpilot.tools.definition import (
    ToolDefinition,
    ToolInputSchema,
    ToolSideEffect,
)
from testpilot.tools.registry import ToolRegistry


class CollectEvidenceInput(ToolInputSchema):
    evidence_type: EvidenceType = Field(..., description="Category of supporting evidence.")
    summary: str = Field(..., min_length=1, description="Concise factual observation summary.")
    url: str | None = Field(default=None, description="Page URL where evidence was observed.")
    screenshot_path: str | None = Field(
        default=None,
        description="File path returned by the screenshot tool (required for screenshot type).",
    )
    details: dict[str, Any] = Field(
        default_factory=dict,
        description="Structured details such as status codes or console error messages.",
    )


class RecordBugInput(ToolInputSchema):
    title: str = Field(..., min_length=1, description="Short, descriptive bug title.")
    severity: BugSeverity = Field(default=BugSeverity.MEDIUM, description="Estimated severity.")
    affected_page: str = Field(..., min_length=1, description="URL or route where bug occurs.")
    expected_behavior: str = Field(..., min_length=1, description="Expected correct behavior.")
    actual_behavior: str = Field(..., min_length=1, description="Observed buggy behavior.")
    reproduction_steps: list[str] = Field(
        ...,
        min_length=1,
        description="Ordered steps to reproduce the failure.",
    )
    evidence_ids: list[str] = Field(
        default_factory=list,
        description="Evidence IDs previously returned by collect_evidence.",
    )
    reproduced: bool = Field(
        default=False,
        description="True if the agent reproduced the failure (e.g. after reset_page).",
    )


class RecordPassedCheckInput(ToolInputSchema):
    feature: str = Field(..., min_length=1, description="Name of the tested feature or flow.")
    notes: str = Field(default="", description="Brief verification notes.")


def register_qa_tools(
    registry: ToolRegistry,
    store: SQLiteQAReportStore,
    run_id: str,
    *,
    timeout_seconds: float = 10.0,
) -> ToolRegistry:
    """Register QA evidence-collection and bug-recording tools bound to `run_id`."""

    def collect_evidence(
        evidence_type: EvidenceType,
        summary: str,
        url: str | None = None,
        screenshot_path: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        data = dict(details or {})
        if url is not None:
            data["url"] = url
        if screenshot_path is not None:
            data["screenshot_path"] = screenshot_path
        item = store.add_evidence(
            EvidenceItem(
                run_id=run_id,
                evidence_type=evidence_type,
                summary=summary,
                data=data,
            )
        )
        return {
            "evidence_id": item.evidence_id,
            "evidence_type": item.evidence_type.value,
            "summary": item.summary,
        }

    def record_suspected_bug(
        title: str,
        affected_page: str,
        expected_behavior: str,
        actual_behavior: str,
        reproduction_steps: list[str],
        severity: BugSeverity = BugSeverity.MEDIUM,
        evidence_ids: list[str] | None = None,
        reproduced: bool = False,
    ) -> dict[str, Any]:
        finding = BugFinding(
            run_id=run_id,
            title=title,
            severity=severity,
            affected_page=affected_page,
            expected_behavior=expected_behavior,
            actual_behavior=actual_behavior,
            reproduction_steps=reproduction_steps,
            status=BugVerificationStatus.SUSPECTED,
            evidence_ids=list(evidence_ids or []),
            reproduced=reproduced,
        )
        stored, is_duplicate = store.record_finding(finding)
        return {
            "bug_id": stored.bug_id,
            "status": stored.status.value,
            "duplicate_prevented": is_duplicate,
            "evidence_ids": stored.evidence_ids,
        }

    def record_passed_check(feature: str, notes: str = "") -> dict[str, str]:
        store.add_passed_check(run_id, PassedCheck(feature=feature, notes=notes))
        return {"feature": feature, "status": "passed"}

    for tool in [
        ToolDefinition(
            name="collect_evidence",
            description="Record supporting evidence (screenshot, console error, network error, or observation) and receive an evidence_id.",
            input_schema=CollectEvidenceInput,
            func=collect_evidence,
            timeout_seconds=timeout_seconds,
            side_effect=ToolSideEffect.READ_ONLY,
        ),
        ToolDefinition(
            name="record_suspected_bug",
            description="Record a suspected website bug with reproduction steps and linked evidence_ids.",
            input_schema=RecordBugInput,
            func=record_suspected_bug,
            timeout_seconds=timeout_seconds,
            side_effect=ToolSideEffect.READ_ONLY,
        ),
        ToolDefinition(
            name="record_passed_check",
            description="Record a website feature or user flow that was tested and passed.",
            input_schema=RecordPassedCheckInput,
            func=record_passed_check,
            timeout_seconds=timeout_seconds,
            side_effect=ToolSideEffect.READ_ONLY,
        ),
    ]:
        registry.register(tool)
    return registry
