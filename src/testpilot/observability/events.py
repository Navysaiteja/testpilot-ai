"""Structured execution event collection with redaction, persistence, and streaming."""

from collections import defaultdict
from collections.abc import Callable
import threading
from typing import Any

from testpilot.guardrails.sanitization import redact_secrets, sanitize_log_data
from testpilot.models import AgentEvent, AgentEventType
from testpilot.observability.stream import EventStreamBroker
from testpilot.persistence.trace_store import SQLiteTraceStore


class EventCollector:
    """Records sanitized `AgentEvent`s, assigns sequence numbers, and dispatches sinks."""

    def __init__(
        self,
        sink: Callable[[AgentEvent], None] | None = None,
        *,
        trace_store: SQLiteTraceStore | None = None,
        stream_broker: EventStreamBroker | None = None,
    ) -> None:
        self._events: list[AgentEvent] = []
        self._seq_by_run: dict[str, int] = defaultdict(int)
        self._lock = threading.Lock()
        self._sink = sink
        self._trace_store = trace_store
        self._stream_broker = stream_broker

    def emit(
        self,
        run_id: str,
        event_type: AgentEventType,
        *,
        step: int = 0,
        message: str = "",
        data: dict[str, Any] | None = None,
    ) -> AgentEvent:
        """Create, sequence, redact, persist, and publish a structured `AgentEvent`."""
        with self._lock:
            self._seq_by_run[run_id] += 1
            seq = self._seq_by_run[run_id]

        event = AgentEvent(
            run_id=run_id,
            sequence=seq,
            step=step,
            event_type=event_type,
            message=redact_secrets(message),
            data=sanitize_log_data(data or {}),
        )
        with self._lock:
            self._events.append(event)

        if self._trace_store is not None:
            self._trace_store.append(event)
        if self._stream_broker is not None:
            self._stream_broker.publish(event)
        if self._sink is not None:
            self._sink(event)
        return event

    def list_events(self, run_id: str | None = None) -> list[AgentEvent]:
        """Return recorded events, preferring persisted traces when `run_id` is given."""
        if run_id is not None and self._trace_store is not None:
            return self._trace_store.get_events(run_id)
        with self._lock:
            if run_id is None:
                return list(self._events)
            return [e for e in self._events if e.run_id == run_id]
