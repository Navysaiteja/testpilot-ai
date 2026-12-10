"""SQLite persistence for bug findings, evidence items, passed checks, and QA reports."""

from pathlib import Path
import sqlite3
import threading

from testpilot.evaluation.models import (
    BugFinding,
    EvidenceItem,
    PassedCheck,
    QAReport,
)


class SQLiteQAReportStore:
    """Stores QA evidence, bug findings (with deduplication), and final reports in SQLite."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_target = str(db_path)
        self._is_memory = self._db_target == ":memory:"
        self._lock = threading.Lock()

        if not self._is_memory:
            Path(self._db_target).parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(
            self._db_target, timeout=30.0, check_same_thread=False
        )
        self._conn.row_factory = sqlite3.Row
        if not self._is_memory:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS bug_evidence (
                    evidence_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    evidence_type TEXT NOT NULL,
                    evidence_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS bug_findings (
                    bug_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    fingerprint TEXT NOT NULL,
                    status TEXT NOT NULL,
                    finding_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(run_id, fingerprint)
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS passed_checks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    feature TEXT NOT NULL,
                    check_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS qa_reports (
                    report_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL UNIQUE,
                    report_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.commit()

    def add_evidence(self, item: EvidenceItem) -> EvidenceItem:
        """Persist an `EvidenceItem` linked to `item.run_id`."""
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO bug_evidence (evidence_id, run_id, evidence_type, evidence_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    item.evidence_id,
                    item.run_id,
                    item.evidence_type.value,
                    item.model_dump_json(),
                    item.created_at.isoformat(),
                ),
            )
            self._conn.commit()
        return item

    def list_evidence(self, run_id: str) -> list[EvidenceItem]:
        """Retrieve all `EvidenceItem`s recorded for `run_id`."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT evidence_json FROM bug_evidence WHERE run_id = ? ORDER BY created_at ASC",
                (run_id,),
            ).fetchall()
        return [EvidenceItem.model_validate_json(r["evidence_json"]) for r in rows]

    def record_finding(self, finding: BugFinding) -> tuple[BugFinding, bool]:
        """Store a `BugFinding`, deduplicating by `(run_id, fingerprint)`.

        Returns `(stored_finding, is_duplicate)`.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT finding_json FROM bug_findings WHERE run_id = ? AND fingerprint = ?",
                (finding.run_id, finding.fingerprint),
            ).fetchone()

            if row is not None:
                existing = BugFinding.model_validate_json(row["finding_json"])
                merged_evidence = list(
                    dict.fromkeys([*existing.evidence_ids, *finding.evidence_ids])
                )
                updated = existing.model_copy(
                    update={
                        "evidence_ids": merged_evidence,
                        "reproduced": existing.reproduced or finding.reproduced,
                    }
                )
                self._conn.execute(
                    """
                    UPDATE bug_findings
                    SET finding_json = ?, status = ?
                    WHERE bug_id = ?
                    """,
                    (updated.model_dump_json(), updated.status.value, updated.bug_id),
                )
                self._conn.commit()
                return updated, True

            self._conn.execute(
                """
                INSERT INTO bug_findings (bug_id, run_id, fingerprint, status, finding_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    finding.bug_id,
                    finding.run_id,
                    finding.fingerprint,
                    finding.status.value,
                    finding.model_dump_json(),
                    finding.created_at.isoformat(),
                ),
            )
            self._conn.commit()
            return finding, False

    def update_finding(self, finding: BugFinding) -> None:
        """Update an existing finding's verification status and notes."""
        with self._lock:
            self._conn.execute(
                """
                UPDATE bug_findings
                SET status = ?, finding_json = ?
                WHERE bug_id = ?
                """,
                (finding.status.value, finding.model_dump_json(), finding.bug_id),
            )
            self._conn.commit()

    def list_findings(self, run_id: str) -> list[BugFinding]:
        """Retrieve all `BugFinding`s for `run_id`."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT finding_json FROM bug_findings WHERE run_id = ? ORDER BY created_at ASC",
                (run_id,),
            ).fetchall()
        return [BugFinding.model_validate_json(r["finding_json"]) for r in rows]

    def add_passed_check(self, run_id: str, check: PassedCheck) -> None:
        """Record a passing feature check for `run_id`."""
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO passed_checks (run_id, feature, check_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    run_id,
                    check.feature,
                    check.model_dump_json(),
                    check.created_at.isoformat(),
                ),
            )
            self._conn.commit()

    def list_passed_checks(self, run_id: str) -> list[PassedCheck]:
        """Retrieve all passed checks for `run_id`."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT check_json FROM passed_checks WHERE run_id = ? ORDER BY id ASC",
                (run_id,),
            ).fetchall()
        return [PassedCheck.model_validate_json(r["check_json"]) for r in rows]

    def save_report(self, report: QAReport) -> None:
        """Persist or replace the `QAReport` for `report.run_id`."""
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO qa_reports (report_id, run_id, report_json, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    report_id = excluded.report_id,
                    report_json = excluded.report_json,
                    created_at = excluded.created_at
                """,
                (
                    report.report_id,
                    report.run_id,
                    report.model_dump_json(),
                    report.created_at.isoformat(),
                ),
            )
            self._conn.commit()

    def get_report(self, run_id: str) -> QAReport | None:
        """Retrieve the persisted `QAReport` for `run_id`, or None."""
        with self._lock:
            row = self._conn.execute(
                "SELECT report_json FROM qa_reports WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        return QAReport.model_validate_json(row["report_json"])

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()
