"""Evaluation: structured bug verification, evidence storage, and QA report generation."""

from testpilot.evaluation.benchmark import (
    NOVASHOP_EXPECTED_FEATURES,
    NOVASHOP_GROUND_TRUTH_BUGS,
    AgentEvaluationSummary,
    EvaluationSuiteResult,
    HarnessCheckResult,
    HarnessEvaluationSummary,
    TrialEvaluationMetrics,
    run_agent_evaluation,
    run_evaluation_suite,
    run_harness_evaluation,
    score_report_against_ground_truth,
)
from testpilot.evaluation.models import (
    BugFinding,
    BugSeverity,
    BugVerificationStatus,
    EvidenceItem,
    EvidenceType,
    PassedCheck,
    QAReport,
    compute_bug_fingerprint,
)
from testpilot.evaluation.qa_tools import register_qa_tools
from testpilot.evaluation.reporter import generate_qa_report
from testpilot.evaluation.store import SQLiteQAReportStore
from testpilot.evaluation.verifier import BugVerifier

__all__ = [
    "AgentEvaluationSummary",
    "BugFinding",
    "BugSeverity",
    "BugVerificationStatus",
    "BugVerifier",
    "EvaluationSuiteResult",
    "EvidenceItem",
    "EvidenceType",
    "HarnessCheckResult",
    "HarnessEvaluationSummary",
    "NOVASHOP_EXPECTED_FEATURES",
    "NOVASHOP_GROUND_TRUTH_BUGS",
    "PassedCheck",
    "QAReport",
    "SQLiteQAReportStore",
    "TrialEvaluationMetrics",
    "compute_bug_fingerprint",
    "generate_qa_report",
    "register_qa_tools",
    "run_agent_evaluation",
    "run_evaluation_suite",
    "run_harness_evaluation",
    "score_report_against_ground_truth",
]
