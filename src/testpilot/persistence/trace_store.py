"""SQLite persistence store for structured execution trace events."""

from datetime import datetime
import json
from pathlib import Path
import sqlite3
import threading

from testpilot.models import AgentEvent, AgentEventType


class SQLiteTraceStore:
    """Persists and retrieves chronological `AgentEvent` traces in SQLite."""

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
                CREATE TABLE IF NOT EXISTS execution_traces (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    sequence INTEGER NOT NULL,
                    step INTEGER NOT NULL,
                    event_type TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    message TEXT NOT NULL,
                    data_json TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_execution_traces_run_seq
                ON execution_traces (run_id, sequence, id)
                """
            )
            self._conn.commit()

    def append(self, event: AgentEvent) -> None:
        """Persist a single `AgentEvent` to SQLite."""
        data_json = json.dumps(event.data, default=str)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO execution_traces (
                    run_id, sequence, step, event_type, timestamp, message, data_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.run_id,
                    event.sequence,
                    event.step,
                    event.event_type.value,
                    event.timestamp.isoformat(),
                    event.message,
                    data_json,
                ),
            )
            self._conn.commit()

    def get_events(self, run_id: str, *, after_sequence: int = 0) -> list[AgentEvent]:
        """Retrieve events for `run_id` in strict sequence order."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT run_id, sequence, step, event_type, timestamp, message, data_json
                FROM execution_traces
                WHERE run_id = ? AND sequence > ?
                ORDER BY sequence ASC, id ASC
                """,
                (run_id, after_sequence),
            ).fetchall()

        return [
            AgentEvent(
                run_id=row["run_id"],
                sequence=int(row["sequence"]),
                step=int(row["step"]),
                event_type=AgentEventType(row["event_type"]),
                timestamp=datetime.fromisoformat(row["timestamp"]),
                message=row["message"],
                data=json.loads(row["data_json"]),
            )
            for row in rows
        ]

    def clear_run(self, run_id: str) -> int:
        """Delete all trace events for `run_id` and return deleted row count."""
        with self._lock:
            cursor = self._conn.execute(
                "DELETE FROM execution_traces WHERE run_id = ?",
                (run_id,),
            )
            self._conn.commit()
            return cursor.rowcount

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()
