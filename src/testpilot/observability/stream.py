"""Async pub/sub broker for streaming real-time `AgentEvent`s over SSE."""

import asyncio
from collections import defaultdict
from collections.abc import AsyncIterator
import threading

from testpilot.models import AgentEvent, AgentEventType

TERMINAL_EVENT_TYPES: frozenset[AgentEventType] = frozenset(
    {
        AgentEventType.RUN_FINISHED,
        AgentEventType.RUN_FAILED,
        AgentEventType.RUN_CANCELLED,
        AgentEventType.GUARDRAIL_TRIGGERED,
    }
)


class EventStreamBroker:
    """In-memory per-run pub/sub broker for real-time SSE event streaming."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscribers: dict[str, set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[AgentEvent]]]] = defaultdict(set)

    def publish(self, event: AgentEvent) -> None:
        """Broadcast `event` to all active subscribers for `event.run_id`."""
        with self._lock:
            targets = list(self._subscribers.get(event.run_id, ()))

        for loop, queue in targets:
            try:
                running_loop = asyncio.get_running_loop()
            except RuntimeError:
                running_loop = None

            if running_loop is loop:
                queue.put_nowait(event)
            else:
                loop.call_soon_threadsafe(queue.put_nowait, event)

    async def subscribe(self, run_id: str) -> AsyncIterator[AgentEvent]:
        """Yield live `AgentEvent`s for `run_id`, cleaning up on disconnect."""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[AgentEvent] = asyncio.Queue()
        entry = (loop, queue)
        with self._lock:
            self._subscribers[run_id].add(entry)
        try:
            while True:
                event = await queue.get()
                yield event
        finally:
            with self._lock:
                subs = self._subscribers.get(run_id)
                if subs is not None:
                    subs.discard(entry)
                    if not subs:
                        del self._subscribers[run_id]

    def subscriber_count(self, run_id: str) -> int:
        """Return the number of active subscribers for `run_id`."""
        with self._lock:
            return len(self._subscribers.get(run_id, ()))
