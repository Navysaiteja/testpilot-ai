"""Structured models for bug findings, supporting evidence, and QA reports."""

from datetime import datetime, timezone
from enum import Enum
import re
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from testpilot.models import RunMetrics


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def compute_bug_fingerprint(title: str, affected_page: str) -> str:
    """Create a normalized fingerprint for duplicate bug-report detection."""
    norm_title = re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()
    norm_page = affected_page.strip().lower().rstrip("/")
    return f"{norm_page}::{norm_title}"


class BugSeverity(str, Enum):
    """Impact severity of a discovered website bug."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class BugVerificationStatus(str, Enum):
    """Verification state of a reported finding."""

    SUSPECTED = "suspected"
    VERIFIED = "verified"
    UNABLE_TO_VERIFY = "unable_to_verify"


class EvidenceType(str, Enum):
    """Types of supporting evidence linked to a bug finding."""

    SCREENSHOT = "screenshot"
    CONSOLE_ERROR = "console_error"
    NETWORK_ERROR = "network_error"
    BROWSER_OBSERVATION = "browser_observation"


class EvidenceItem(BaseModel):
    """Recorded piece of evidence collected from actual browser/tool observations."""

    evidence_id: str = Field(default_factory=lambda: f"ev_{uuid4().hex[:12]}")
    run_id: str = Field(..., min_length=1)
    evidence_type: EvidenceType
    summary: str = Field(..., min_length=1)
    data: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=_utc_now)


class BugFinding(BaseModel):
    """Structured website bug finding with reproduction steps and evidence links."""

    bug_id: str = Field(default_factory=lambda: f"bug_{uuid4().hex[:12]}")
    run_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    severity: BugSeverity = BugSeverity.MEDIUM
    affected_page: str = Field(..., min_length=1)
    expected_behavior: str = Field(..., min_length=1)
    actual_behavior: str = Field(..., min_length=1)
    reproduction_steps: list[str] = Field(..., min_length=1)
    status: BugVerificationStatus = BugVerificationStatus.SUSPECTED
    verification_notes: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    reproduced: bool = False
    fingerprint: str = ""
    created_at: datetime = Field(default_factory=_utc_now)

    def model_post_init(self, __context: Any) -> None:
        if not self.fingerprint:
            self.fingerprint = compute_bug_fingerprint(self.title, self.affected_page)


class PassedCheck(BaseModel):
    """Recorded verification of a working website feature."""

    feature: str = Field(..., min_length=1)
    notes: str = ""
    created_at: datetime = Field(default_factory=_utc_now)


class QAReport(BaseModel):
    """Final structured QA report for an agent testing run."""

    report_id: str = Field(default_factory=lambda: f"rep_{uuid4().hex[:12]}")
    run_id: str = Field(..., min_length=1)
    target_url: str | None = None
    verified_bugs: list[BugFinding] = Field(default_factory=list)
    unverified_findings: list[BugFinding] = Field(default_factory=list)
    passed_tests: list[str] = Field(default_factory=list)
    untested_features: list[str] = Field(default_factory=list)
    testing_coverage: dict[str, Any] = Field(default_factory=dict)
    metrics: RunMetrics | None = None
    created_at: datetime = Field(default_factory=_utc_now)
