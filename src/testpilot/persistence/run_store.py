"""SQLite persistence store for AgentRunState snapshots."""

from pathlib import Path
import sqlite3
import threading

from testpilot.models import AgentRunState


class SQLiteRunStore:
    """Persists and retrieves `AgentRunState` snapshots in SQLite."""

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
                CREATE TABLE IF NOT EXISTS agent_runs (
                    run_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    objective TEXT NOT NULL,
                    current_step INTEGER NOT NULL,
                    state_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.commit()

    def save(self, state: AgentRunState) -> None:
        """Insert or update an `AgentRunState` snapshot."""
        state_json = state.model_dump_json()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO agent_runs (run_id, status, objective, current_step, state_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    status = excluded.status,
                    objective = excluded.objective,
                    current_step = excluded.current_step,
                    state_json = excluded.state_json,
                    updated_at = excluded.updated_at
                """,
                (
                    state.run_id,
                    state.status.value,
                    state.objective,
                    state.current_step,
                    state_json,
                    state.updated_at.isoformat(),
                ),
            )
            self._conn.commit()

    def get(self, run_id: str) -> AgentRunState | None:
        """Load an `AgentRunState` by `run_id`, or return None if not found."""
        with self._lock:
            row = self._conn.execute(
                "SELECT state_json FROM agent_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        return AgentRunState.model_validate_json(row["state_json"])

    def list_runs(self, *, visitor_id: str | None = None) -> list[AgentRunState]:
        """Return persisted `AgentRunState` records, optionally filtered by `visitor_id`."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT state_json FROM agent_runs ORDER BY updated_at DESC"
            ).fetchall()
        runs = [AgentRunState.model_validate_json(row["state_json"]) for row in rows]
        if visitor_id is not None:
            return [r for r in runs if r.visitor_id == visitor_id]
        return runs

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()
