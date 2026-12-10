"""Evidence-based bug verifier preventing LLM false positives."""

from dataclasses import dataclass
from typing import Sequence

from testpilot.evaluation.models import (
    BugFinding,
    BugVerificationStatus,
    EvidenceItem,
    EvidenceType,
)
from testpilot.models import AgentRunState


@dataclass(frozen=True, slots=True)
class _ObservedEvidenceSnapshot:
    screenshot_paths: set[str]
    has_console_errors: bool
    has_network_errors: bool
    has_horizontal_overflow: bool
    has_failed_browser_action: bool

    @property
    def has_any_defect_signal(self) -> bool:
        return (
            self.has_console_errors
            or self.has_network_errors
            or self.has_horizontal_overflow
            or self.has_failed_browser_action
        )

    @classmethod
    def from_run_state(cls, state: AgentRunState) -> "_ObservedEvidenceSnapshot":
        screenshots: set[str] = set()
        has_console = False
        has_network = False
        has_overflow = False
        has_failed_action = False

        for res in state.tool_results:
            if not res.success:
                if res.tool_name in {"navigate", "click", "fill"}:
                    has_failed_action = True
                continue
            if res.tool_name == "screenshot" and isinstance(res.output, dict):
                path = res.output.get("path")
                if isinstance(path, str) and path:
                    screenshots.add(path)
            elif res.tool_name == "get_console_errors" and isinstance(res.output, list):
                if len(res.output) > 0:
                    has_console = True
            elif res.tool_name == "get_network_errors" and isinstance(res.output, dict):
                net_errs = res.output.get("network_errors") or []
                if len(net_errs) > 0:
                    has_network = True
            elif res.tool_name in {"inspect_page", "resize_viewport"} and isinstance(res.output, dict):
                if res.output.get("horizontal_overflow") is True:
                    has_overflow = True
            elif res.tool_name == "navigate" and isinstance(res.output, dict):
                status = res.output.get("status")
                if isinstance(status, int) and status >= 400:
                    has_network = True

        return cls(
            screenshot_paths=screenshots,
            has_console_errors=has_console,
            has_network_errors=has_network,
            has_horizontal_overflow=has_overflow,
            has_failed_browser_action=has_failed_action,
        )


class BugVerifier:
    """Independently verifies suspected bugs against actual recorded tool evidence."""

    def verify_finding(
        self,
        finding: BugFinding,
        *,
        state: AgentRunState,
        evidence_items: Sequence[EvidenceItem],
    ) -> BugFinding:
        """Classify `finding` as `VERIFIED` or `UNABLE_TO_VERIFY` from recorded observations."""
        if not finding.evidence_ids:
            return finding.model_copy(
                update={
                    "status": BugVerificationStatus.UNABLE_TO_VERIFY,
                    "verification_notes": "No supporting evidence IDs linked to this finding.",
                }
            )

        evidence_by_id = {item.evidence_id: item for item in evidence_items}
        snapshot = _ObservedEvidenceSnapshot.from_run_state(state)

        corroborated: list[str] = []
        rejected_reasons: list[str] = []

        for eid in finding.evidence_ids:
            item = evidence_by_id.get(eid)
            if item is None:
                rejected_reasons.append(f"{eid}: evidence ID not found in run store")
                continue

            if item.evidence_type == EvidenceType.SCREENSHOT:
                shot_path = item.data.get("screenshot_path")
                if not (isinstance(shot_path, str) and shot_path in snapshot.screenshot_paths):
                    rejected_reasons.append(f"{eid}: screenshot path not produced by screenshot tool")
                elif not snapshot.has_any_defect_signal:
                    rejected_reasons.append(
                        f"{eid}: screenshot exists but no defect signal (console/network/overflow/failure) was observed"
                    )
                else:
                    corroborated.append(eid)
            elif item.evidence_type == EvidenceType.CONSOLE_ERROR:
                if snapshot.has_console_errors:
                    corroborated.append(eid)
                else:
                    rejected_reasons.append(f"{eid}: no console errors observed in tool results")
            elif item.evidence_type == EvidenceType.NETWORK_ERROR:
                if snapshot.has_network_errors:
                    corroborated.append(eid)
                else:
                    rejected_reasons.append(f"{eid}: no network errors observed in tool results")
            elif item.evidence_type == EvidenceType.BROWSER_OBSERVATION:
                if snapshot.has_any_defect_signal:
                    corroborated.append(eid)
                else:
                    rejected_reasons.append(
                        f"{eid}: no defect signal (overflow, failed action, console, or network error) observed"
                    )

        if not corroborated:
            reason_text = "; ".join(rejected_reasons) if rejected_reasons else "No corroborated evidence."
            return finding.model_copy(
                update={
                    "status": BugVerificationStatus.UNABLE_TO_VERIFY,
                    "verification_notes": f"Verification failed: {reason_text}",
                }
            )

        notes = f"Corroborated by recorded evidence: {', '.join(corroborated)}."
        if rejected_reasons:
            notes += f" Uncorroborated items: {'; '.join(rejected_reasons)}."
        return finding.model_copy(
            update={
                "status": BugVerificationStatus.VERIFIED,
                "verification_notes": notes,
            }
        )
