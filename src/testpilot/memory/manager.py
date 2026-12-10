"""SQLite-backed MemoryManager for persistent per-session agent history."""

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Sequence

from google.genai import types
from pydantic import TypeAdapter

from testpilot.models import (
    LLMMessage,
    LLMResponse,
    MessageRole,
    ToolCall,
    ToolExecutionResult,
)

_TOOL_CALL_LIST_ADAPTER = TypeAdapter(list[ToolCall])
_TOOL_RESULT_LIST_ADAPTER = TypeAdapter(list[ToolExecutionResult])


def _utc_iso() -> str:
    """Return the current UTC timestamp as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _serialize_provider_content(content: Any) -> tuple[str | None, str | None]:
    """Serialize opaque provider continuation content for SQLite storage."""
    if content is None:
        return None, None
    if isinstance(content, types.Content):
        return "gemini_content", content.model_dump_json(exclude_none=True)
    return "json", json.dumps(content)


def _deserialize_provider_content(kind: str | None, raw: str | None) -> Any:
    """Restore opaque provider continuation content from SQLite storage."""
    if kind is None or raw is None:
        return None
    if kind == "gemini_content":
        return types.Content.model_validate_json(raw)
    if kind == "json":
        return json.loads(raw)
    return None


def sqlite_path_from_url(database_url: str) -> str:
    """Extract a SQLite file path (or `:memory:`) from a SQLite URL."""
    if database_url == "sqlite:///:memory:":
        return ":memory:"
    prefix = "sqlite:///"
    if database_url.startswith(prefix):
        return database_url[len(prefix) :]
    return database_url


class MemoryManager:
    """Stores and retrieves chronological conversation history per session in SQLite.

    Independent of the orchestrator and browser tools. Preserves full history
    across application restarts, including Gemini continuation metadata.
    """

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
        """Create the session_messages table and index if they do not exist."""
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS session_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    text TEXT,
                    tool_calls_json TEXT NOT NULL,
                    tool_results_json TEXT NOT NULL,
                    provider_content_kind TEXT,
                    provider_content_json TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_session_messages_session_seq
                ON session_messages (session_id, seq, id)
                """
            )
            self._conn.commit()

    def add_message(self, session_id: str, message: LLMMessage) -> None:
        """Append an `LLMMessage` to `session_id` in chronological order."""
        if not session_id or not session_id.strip():
            raise ValueError("session_id must be a non-empty string.")

        tool_calls_json = _TOOL_CALL_LIST_ADAPTER.dump_json(message.tool_calls).decode("utf-8")
        tool_results_json = _TOOL_RESULT_LIST_ADAPTER.dump_json(message.tool_results).decode("utf-8")
        pc_kind, pc_json = _serialize_provider_content(message.provider_content)

        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(MAX(seq), -1) + 1 AS next_seq FROM session_messages WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            next_seq = int(row["next_seq"]) if row is not None else 0

            self._conn.execute(
                """
                INSERT INTO session_messages (
                    session_id, seq, role, text, tool_calls_json,
                    tool_results_json, provider_content_kind, provider_content_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    next_seq,
                    message.role.value,
                    message.text,
                    tool_calls_json,
                    tool_results_json,
                    pc_kind,
                    pc_json,
                    _utc_iso(),
                ),
            )
            self._conn.commit()

    def add_user_message(self, session_id: str, text: str) -> LLMMessage:
        """Store a user message in `session_id` and return the created `LLMMessage`."""
        msg = LLMMessage(role=MessageRole.USER, text=text)
        self.add_message(session_id, msg)
        return msg

    def add_model_response(self, session_id: str, response: LLMResponse) -> LLMMessage:
        """Store a normalized `LLMResponse` (preserving raw_model_content) in `session_id`."""
        msg = LLMMessage(
            role=MessageRole.MODEL,
            text=response.text,
            tool_calls=list(response.tool_calls),
            provider_content=response.raw_model_content,
        )
        self.add_message(session_id, msg)
        return msg

    def add_tool_results(
        self,
        session_id: str,
        results: Sequence[ToolExecutionResult],
    ) -> LLMMessage:
        """Store tool execution observations in `session_id`."""
        msg = LLMMessage(role=MessageRole.TOOL, tool_results=list(results))
        self.add_message(session_id, msg)
        return msg

    def get_history(self, session_id: str) -> list[LLMMessage]:
        """Retrieve all messages for `session_id` in chronological order."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT role, text, tool_calls_json, tool_results_json,
                       provider_content_kind, provider_content_json
                FROM session_messages
                WHERE session_id = ?
                ORDER BY seq ASC, id ASC
                """,
                (session_id,),
            ).fetchall()

        return [self._row_to_message(row) for row in rows]

    def get_recent_messages(self, session_id: str, limit: int) -> list[LLMMessage]:
        """Retrieve up to the most recent `limit` messages in chronological order."""
        if limit <= 0:
            return []
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT role, text, tool_calls_json, tool_results_json,
                       provider_content_kind, provider_content_json
                FROM (
                    SELECT seq, id, role, text, tool_calls_json, tool_results_json,
                           provider_content_kind, provider_content_json
                    FROM session_messages
                    WHERE session_id = ?
                    ORDER BY seq DESC, id DESC
                    LIMIT ?
                )
                ORDER BY seq ASC, id ASC
                """,
                (session_id, limit),
            ).fetchall()

        return [self._row_to_message(row) for row in rows]

    def count_messages(self, session_id: str) -> int:
        """Return the number of stored messages for `session_id`."""
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM session_messages WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        return int(row["cnt"]) if row is not None else 0

    def list_sessions(self) -> list[str]:
        """Return all distinct session IDs currently stored."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT DISTINCT session_id FROM session_messages ORDER BY session_id ASC"
            ).fetchall()
        return [str(row["session_id"]) for row in rows]

    def clear_session(self, session_id: str) -> int:
        """Delete all stored messages for `session_id` and return the deleted count."""
        with self._lock:
            cursor = self._conn.execute(
                "DELETE FROM session_messages WHERE session_id = ?",
                (session_id,),
            )
            self._conn.commit()
            return cursor.rowcount

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()

    @staticmethod
    def _row_to_message(row: sqlite3.Row) -> LLMMessage:
        return LLMMessage(
            role=MessageRole(row["role"]),
            text=row["text"],
            tool_calls=_TOOL_CALL_LIST_ADAPTER.validate_json(row["tool_calls_json"]),
            tool_results=_TOOL_RESULT_LIST_ADAPTER.validate_json(row["tool_results_json"]),
            provider_content=_deserialize_provider_content(
                row["provider_content_kind"],
                row["provider_content_json"],
            ),
        )
