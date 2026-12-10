"""AgentHarness: top-level runtime infrastructure wiring and lifecycle management."""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
import inspect
from pathlib import Path
from typing import Any, Self

from testpilot.config import Settings, get_settings
from testpilot.context import ContextConfig, ContextManager
from testpilot.llm import GeminiLLMClient, LLMClient
from testpilot.memory import MemoryManager, sqlite_path_from_url
from testpilot.models import AgentConfig, AgentEvent, AgentRunState, LLMMessage, RunMetrics
from testpilot.observability import EventCollector, EventStreamBroker, compute_run_metrics
from testpilot.orchestrator import Orchestrator
from testpilot.persistence import SQLiteRunStore, SQLiteTraceStore
from testpilot.tools import ExecutionPolicy, ToolExecutor, ToolRegistry


@dataclass(frozen=True, slots=True)
class AgentRunResult:
    """Outcome bundle returned by `AgentHarness.run_objective`."""

    state: AgentRunState
    events: list[AgentEvent]
    verification_output: Any = None


class AgentHarness:
    """Reusable runtime infrastructure connecting all agent subsystems.

    Initializes and owns the lifecycle of `MemoryManager`, `SQLiteRunStore`,
    `SQLiteTraceStore`, `ContextManager`, `ToolExecutor`, `EventCollector`,
    `EventStreamBroker`, and `Orchestrator`.
    """

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        tool_registry: ToolRegistry | None = None,
        llm_client: LLMClient | None = None,
        execution_policy: ExecutionPolicy | None = None,
        context_config: ContextConfig | None = None,
        db_path: str | Path | None = None,
        event_sink: Callable[[AgentEvent], None] | None = None,
        stream_broker: EventStreamBroker | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._registry = tool_registry or ToolRegistry()
        self._llm = llm_client or GeminiLLMClient(self._settings)
        self._policy = execution_policy or ExecutionPolicy()

        resolved_db = (
            str(db_path)
            if db_path is not None
            else sqlite_path_from_url(self._settings.database_url)
        )
        self._memory = MemoryManager(resolved_db)
        self._run_store = SQLiteRunStore(resolved_db)
        self._trace_store = SQLiteTraceStore(resolved_db)
        self._stream_broker = stream_broker or EventStreamBroker()

        resolved_context_cfg = context_config or ContextConfig(
            max_context_tokens=self._settings.context_max_tokens
        )
        self._context_manager = ContextManager(resolved_context_cfg)
        self._tool_executor = ToolExecutor(self._registry, policy=self._policy)
        self._event_collector = EventCollector(
            sink=event_sink,
            trace_store=self._trace_store,
            stream_broker=self._stream_broker,
        )

        self._orchestrator = Orchestrator(
            llm_client=self._llm,
            tool_registry=self._registry,
            tool_executor=self._tool_executor,
            memory=self._memory,
            context_manager=self._context_manager,
            run_store=self._run_store,
            event_collector=self._event_collector,
        )
        self._closed = False

    @property
    def registry(self) -> ToolRegistry:
        return self._registry

    @property
    def memory(self) -> MemoryManager:
        return self._memory

    @property
    def run_store(self) -> SQLiteRunStore:
        return self._run_store

    @property
    def trace_store(self) -> SQLiteTraceStore:
        return self._trace_store

    @property
    def stream_broker(self) -> EventStreamBroker:
        return self._stream_broker

    def _default_agent_config(self) -> AgentConfig:
        return AgentConfig(
            model=self._settings.gemini_model,
            temperature=self._settings.llm_temperature,
            max_steps=self._settings.agent_max_steps,
            timeout_seconds=self._settings.agent_run_timeout_seconds,
        )

    async def run_objective(
        self,
        objective: str,
        *,
        config: AgentConfig | None = None,
        system_instruction: str | None = None,
        run_id: str | None = None,
        visitor_id: str | None = None,
        target_url: str | None = None,
        cancel_event: asyncio.Event | None = None,
        approved_call_ids: set[str] | None = None,
        approved_tools: set[str] | None = None,
        post_run_hook: Callable[[AgentRunState, RunMetrics | None], Any] | None = None,
    ) -> AgentRunResult:
        """Execute a complete agent run for `objective` and return state + events."""
        if self._closed:
            raise RuntimeError("AgentHarness has been closed.")

        state_kwargs: dict = {
            "objective": objective,
            "config": config or self._default_agent_config(),
        }
        if run_id is not None:
            state_kwargs["run_id"] = run_id
        if visitor_id is not None:
            state_kwargs["visitor_id"] = visitor_id
        if target_url is not None:
            state_kwargs["target_url"] = target_url

        state = AgentRunState(**state_kwargs)
        final_state = await self._orchestrator.run(
            state,
            system_instruction=system_instruction,
            cancel_event=cancel_event,
            approved_call_ids=approved_call_ids,
            approved_tools=approved_tools,
        )
        events = self._event_collector.list_events(final_state.run_id)
        verification_output: Any = None
        if post_run_hook is not None:
            metrics = compute_run_metrics(final_state, events)
            hook_result = post_run_hook(final_state, metrics)
            if inspect.isawaitable(hook_result):
                verification_output = await hook_result
            else:
                verification_output = hook_result

        return AgentRunResult(
            state=final_state,
            events=events,
            verification_output=verification_output,
        )

    def get_run(self, run_id: str) -> AgentRunState | None:
        """Retrieve a persisted `AgentRunState` by `run_id`."""
        return self._run_store.get(run_id)

    def get_history(self, run_id: str) -> list[LLMMessage]:
        """Retrieve the full chronological `LLMMessage` history for `run_id`."""
        return self._memory.get_history(run_id)

    def get_events(self, run_id: str | None = None) -> list[AgentEvent]:
        """Retrieve structured execution events."""
        return self._event_collector.list_events(run_id)

    def get_metrics(self, run_id: str) -> RunMetrics | None:
        """Compute `RunMetrics` for a persisted run."""
        state = self._run_store.get(run_id)
        if state is None:
            return None
        events = self._trace_store.get_events(run_id)
        return compute_run_metrics(state, events)

    def close(self) -> None:
        """Release underlying SQLite resources."""
        if not self._closed:
            self._memory.close()
            self._run_store.close()
            self._trace_store.close()
            self._closed = True

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
