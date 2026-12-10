"""FastAPI application factory, health check, run control, observability APIs, and SSE."""

import asyncio
from collections import defaultdict, deque
from collections.abc import AsyncIterator, Callable
from pathlib import Path
import hmac
import threading
import time
from typing import Any, Literal
from urllib.parse import urlparse
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from testpilot.browser import (
    BrowserSecurityPolicy,
    BrowserSession,
    build_qa_system_prompt,
    normalize_origin,
    register_browser_tools,
)
from testpilot.config import Settings, get_settings
from testpilot.evaluation import (
    BugFinding,
    EvaluationSuiteResult,
    EvidenceType,
    QAReport,
    SQLiteQAReportStore,
    generate_qa_report,
    register_qa_tools,
)
from testpilot.harness import AgentHarness
from testpilot.llm import FakeLLMClient, LLMClient
from testpilot.memory import sqlite_path_from_url
from testpilot.models import (
    AgentConfig,
    AgentEvent,
    AgentRunState,
    AgentRunStatus,
    LLMFinishReason,
    LLMMessage,
    LLMResponse,
    RunMetrics,
    TokenUsage,
    ToolCall,
)
from testpilot.observability import (
    TERMINAL_EVENT_TYPES,
    EventStreamBroker,
    compute_run_metrics,
)
from testpilot.observability.logging import configure_logging
from testpilot.persistence import SQLiteRunStore, SQLiteTraceStore
from testpilot.tools import ExecutionPolicy, ToolRegistry

_TERMINAL_RUN_STATUSES: frozenset[AgentRunStatus] = frozenset(
    {
        AgentRunStatus.COMPLETED,
        AgentRunStatus.FAILED,
        AgentRunStatus.CANCELLED,
        AgentRunStatus.TIMED_OUT,
        AgentRunStatus.MAX_STEPS_REACHED,
        AgentRunStatus.TOKEN_BUDGET_EXCEEDED,
        AgentRunStatus.TOOL_BUDGET_EXCEEDED,
        AgentRunStatus.LOOP_DETECTED,
    }
)


class HealthResponse(BaseModel):
    """Response payload for the service health check."""

    status: str
    app_name: str
    version: str
    environment: str


class StartRunRequest(BaseModel):
    """Request payload to start a new autonomous QA test run."""

    target_url: str = Field(..., min_length=1)
    objective: str = Field(..., min_length=1)
    max_steps: int = Field(default=15, ge=1, le=100)
    timeout_seconds: int = Field(default=180, ge=10, le=900)
    max_total_tokens: int | None = Field(default=None, ge=100)
    expected_features: list[str] = Field(default_factory=list)
    mode: Literal["live", "offline_demo"] = "live"


class StartRunResponse(BaseModel):
    """Response returned immediately when a QA run is queued/started."""

    run_id: str
    status: AgentRunStatus


class CancelRunResponse(BaseModel):
    """Response returned when cancellation is requested for a run."""

    run_id: str
    cancel_requested: bool


class DashboardRunSummary(BaseModel):
    """Compact run row for dashboard overview."""

    run_id: str
    objective: str
    target_url: str | None = None
    status: AgentRunStatus
    current_step: int
    total_tokens_used: int
    verified_bugs: int
    unverified_findings: int
    tool_success_rate: float
    created_at: str
    updated_at: str


class DashboardSummary(BaseModel):
    """Aggregated statistics computed from persisted SQLite runs, reports, and traces."""

    total_runs: int
    completed_runs: int
    active_runs: int
    failed_runs: int
    total_verified_bugs: int
    total_unverified_findings: int
    avg_tool_success_rate: float
    recent_runs: list[DashboardRunSummary]


def _expand_same_site_origins(origin: str) -> list[str]:
    """Allow same-site www/non-www and http->https upgrades while blocking external hosts."""
    parsed = urlparse(origin)
    host = parsed.hostname or ""
    if not host or host in {"localhost", "127.0.0.1", "::1"} or host.replace(".", "").isdigit():
        return [origin]

    port_suffix = f":{parsed.port}" if parsed.port else ""
    hosts = [host]
    if host.startswith("www."):
        hosts.append(host[4:])
    else:
        hosts.append(f"www.{host}")

    schemes = ["http", "https"] if parsed.scheme == "http" else ["https"]
    origins: list[str] = []
    for sch in schemes:
        for h in hosts:
            candidate = f"{sch}://{h}{port_suffix}"
            if candidate not in origins:
                origins.append(candidate)
    return origins


def _build_offline_demo_llm(target_url: str, model_name: str) -> FakeLLMClient:
    """Create a FakeLLMClient that inspects real Playwright results without hallucinating bugs."""

    class _DynamicDemoFakeLLM(FakeLLMClient):
        def __init__(self) -> None:
            super().__init__([])
            self._step = 0
            self._observed_defects: list[dict[str, Any]] = []
            self._nav_ok = False

        async def generate(self, **kwargs: Any) -> LLMResponse:
            self._step += 1
            msgs: list[LLMMessage] = kwargs["messages"]

            if self._step == 1:
                return LLMResponse(
                    tool_calls=[
                        ToolCall(id="demo_nav", name="navigate", arguments={"url": target_url})
                    ],
                    finish_reason=LLMFinishReason.TOOL_CALLS,
                    model=model_name,
                    usage=TokenUsage(input_tokens=60, output_tokens=12, total_tokens=72),
                )

            if self._step == 2:
                nav_res = msgs[-1].tool_results[0] if msgs[-1].tool_results else None
                if nav_res and nav_res.success and isinstance(nav_res.output, dict):
                    status = nav_res.output.get("status")
                    self._nav_ok = status is None or (isinstance(status, int) and status < 400)
                return LLMResponse(
                    tool_calls=[
                        ToolCall(id="demo_insp", name="inspect_page", arguments={}),
                        ToolCall(id="demo_shot_home", name="screenshot", arguments={"label": "home"}),
                        ToolCall(id="demo_con", name="get_console_errors", arguments={}),
                        ToolCall(id="demo_net", name="get_network_errors", arguments={}),
                        ToolCall(
                            id="demo_mob",
                            name="resize_viewport",
                            arguments={"width": 375, "height": 812},
                        ),
                        ToolCall(id="demo_shot_mob", name="screenshot", arguments={"label": "mobile"}),
                        ToolCall(id="demo_reset", name="reset_page", arguments={}),
                    ],
                    finish_reason=LLMFinishReason.TOOL_CALLS,
                    model=model_name,
                    usage=TokenUsage(input_tokens=110, output_tokens=30, total_tokens=140),
                )

            if self._step == 3:
                for res in msgs[-1].tool_results:
                    if not res.success:
                        continue
                    if res.tool_name == "get_console_errors" and isinstance(res.output, list) and res.output:
                        self._observed_defects.append(
                            {
                                "evidence_type": "console_error",
                                "title": "JavaScript console errors detected on page",
                                "severity": "high",
                                "summary": f"Observed {len(res.output)} console error(s): {res.output[0].get('message', '')[:120]}",
                                "expected": "Zero JavaScript console errors",
                                "actual": str(res.output[0].get("message", "Console error")),
                                "steps": [f"Navigate to {target_url}", "Inspect browser console"],
                            }
                        )
                    elif res.tool_name == "get_network_errors" and isinstance(res.output, dict):
                        net_errs = res.output.get("network_errors") or []
                        if net_errs:
                            first = net_errs[0]
                            self._observed_defects.append(
                                {
                                    "evidence_type": "network_error",
                                    "title": f"Failed network request ({first.get('reason', 'error')})",
                                    "severity": "high",
                                    "summary": f"{first.get('method', 'GET')} {first.get('url', target_url)} -> {first.get('reason')}",
                                    "expected": "All page requests return HTTP 2xx/3xx",
                                    "actual": f"{first.get('reason')} on {first.get('url')}",
                                    "steps": [f"Navigate to {target_url}", "Check network responses"],
                                }
                            )
                    elif res.tool_name == "resize_viewport" and isinstance(res.output, dict):
                        if res.output.get("horizontal_overflow") is True:
                            self._observed_defects.append(
                                {
                                    "evidence_type": "browser_observation",
                                    "title": "Mobile viewport (375x812) exhibits horizontal overflow",
                                    "severity": "medium",
                                    "summary": (
                                        f"scroll_width={res.output.get('scroll_width')} > "
                                        f"client_width={res.output.get('client_width')}"
                                    ),
                                    "expected": "Page content fits within 375px mobile viewport",
                                    "actual": f"Horizontal overflow detected ({res.output.get('scroll_width')}px > {res.output.get('client_width')}px)",
                                    "steps": [f"Navigate to {target_url}", "Resize viewport to 375x812"],
                                }
                            )

                calls: list[ToolCall] = []
                if self._nav_ok:
                    calls.append(
                        ToolCall(
                            id="demo_pass",
                            name="record_passed_check",
                            arguments={
                                "feature": "Initial Page Load & Inspection",
                                "notes": "Page loaded cleanly in headless Chromium.",
                            },
                        )
                    )
                for idx, defect in enumerate(self._observed_defects):
                    calls.append(
                        ToolCall(
                            id=f"demo_ev_{idx}",
                            name="collect_evidence",
                            arguments={
                                "evidence_type": defect["evidence_type"],
                                "summary": defect["summary"],
                                "url": target_url,
                            },
                        )
                    )
                if calls:
                    return LLMResponse(
                        tool_calls=calls,
                        finish_reason=LLMFinishReason.TOOL_CALLS,
                        model=model_name,
                        usage=TokenUsage(input_tokens=140, output_tokens=25, total_tokens=165),
                    )

            if self._step == 4 and self._observed_defects:
                ev_ids = [
                    r.output["evidence_id"]
                    for r in msgs[-1].tool_results
                    if r.success and isinstance(r.output, dict) and "evidence_id" in r.output
                ]
                bug_calls = [
                    ToolCall(
                        id=f"demo_bug_{idx}",
                        name="record_suspected_bug",
                        arguments={
                            "title": defect["title"],
                            "severity": defect["severity"],
                            "affected_page": target_url,
                            "expected_behavior": defect["expected"],
                            "actual_behavior": defect["actual"],
                            "reproduction_steps": defect["steps"],
                            "evidence_ids": [ev_ids[idx]] if idx < len(ev_ids) else [],
                            "reproduced": True,
                        },
                    )
                    for idx, defect in enumerate(self._observed_defects)
                ]
                return LLMResponse(
                    tool_calls=bug_calls,
                    finish_reason=LLMFinishReason.TOOL_CALLS,
                    model=model_name,
                    usage=TokenUsage(input_tokens=155, output_tokens=30, total_tokens=185),
                )

            return LLMResponse(
                text=(
                    f"[Offline Demo Mode — Simulated LLM] Completed Playwright checks on {target_url}. "
                    f"Recorded {len(self._observed_defects)} observed issue(s)."
                ),
                finish_reason=LLMFinishReason.STOP,
                model=model_name,
                usage=TokenUsage(input_tokens=165, output_tokens=18, total_tokens=183),
            )

    return _DynamicDemoFakeLLM()


def _format_sse(event: AgentEvent) -> str:
    """Format an `AgentEvent` as a standard Server-Sent Events frame."""
    return (
        f"id: {event.sequence}\n"
        f"event: {event.event_type.value}\n"
        f"data: {event.model_dump_json()}\n\n"
    )


class _SlidingWindowRateLimiter:
    """Thread-safe per-client sliding-window rate limiter (requests per 60s)."""

    def __init__(self, max_per_minute: int) -> None:
        self._max = max_per_minute
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, client_key: str) -> None:
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            bucket = self._hits[client_key]
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= self._max:
                raise HTTPException(
                    status_code=429,
                    detail=f"Rate limit exceeded ({self._max} requests/minute).",
                )
            bucket.append(now)


def create_app(
    settings: Settings | None = None,
    *,
    run_store: SQLiteRunStore | None = None,
    trace_store: SQLiteTraceStore | None = None,
    stream_broker: EventStreamBroker | None = None,
    qa_store: SQLiteQAReportStore | None = None,
    session_tokens: dict[str, str] | None = None,
    llm_client_factory: Callable[[Settings], LLMClient] | None = None,
    evaluation_results_path: Path | None = None,
    frontend_dist_dir: Path | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()
    logger = configure_logging(resolved_settings.log_level)
    db_target = sqlite_path_from_url(resolved_settings.database_url)
    resolved_run_store = run_store or SQLiteRunStore(db_target)
    resolved_trace_store = trace_store or SQLiteTraceStore(db_target)
    resolved_broker = stream_broker or EventStreamBroker()
    resolved_qa_store = qa_store or SQLiteQAReportStore(db_target)
    authorized_tokens = session_tokens
    rate_limiter = _SlidingWindowRateLimiter(resolved_settings.api_rate_limit_per_minute)

    active_cancellations: dict[str, asyncio.Event] = {}
    active_tasks: dict[str, asyncio.Task[None]] = {}

    def _require_api_auth(
        x_api_key: str | None = Header(default=None),
        authorization: str | None = Header(default=None),
        token: str | None = Query(default=None),
    ) -> None:
        if resolved_settings.api_auth_token is None:
            return
        expected = resolved_settings.api_auth_token.get_secret_value()
        supplied = x_api_key or token
        if supplied is None and authorization and authorization.lower().startswith("bearer "):
            supplied = authorization[7:].strip()
        if not supplied:
            raise HTTPException(status_code=401, detail="Missing API authentication token.")
        if not hmac.compare_digest(supplied, expected):
            raise HTTPException(status_code=403, detail="Invalid API authentication token.")

    def _authorize_visitor(
        state: AgentRunState,
        x_visitor_id: str | None,
        query_visitor_id: str | None = None,
    ) -> None:
        if state.visitor_id is None:
            return
        supplied = x_visitor_id or query_visitor_id
        if not supplied or not hmac.compare_digest(supplied, state.visitor_id):
            raise HTTPException(
                status_code=403,
                detail="Access denied: run belongs to a different visitor session.",
            )

    def _authorize_run_access(
        run_id: str,
        x_session_token: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None),
        authorization: str | None = Header(default=None),
        token: str | None = Query(default=None),
    ) -> None:
        if authorized_tokens is not None:
            expected = authorized_tokens.get(run_id)
            if expected is None:
                raise HTTPException(status_code=403, detail="Session not authorized.")
            supplied = x_session_token or token
            if supplied is None and authorization and authorization.lower().startswith("bearer "):
                supplied = authorization[7:].strip()
            if not supplied:
                raise HTTPException(status_code=401, detail="Missing session authorization token.")
            if not hmac.compare_digest(supplied, expected):
                raise HTTPException(status_code=403, detail="Invalid session authorization token.")
            return
        _require_api_auth(x_api_key=x_api_key, authorization=authorization, token=token)

    application = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        debug=resolved_settings.debug,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if settings is not None:
        application.dependency_overrides[get_settings] = lambda: settings

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    def health_check(
        current_settings: Settings = Depends(get_settings),
    ) -> HealthResponse:
        """Return basic service health and configuration metadata."""
        return HealthResponse(
            status="ok",
            app_name=current_settings.app_name,
            version=current_settings.app_version,
            environment=current_settings.environment,
        )

    @application.get("/dashboard", response_model=DashboardSummary, tags=["observability"])
    def get_dashboard(
        x_visitor_id: str | None = Header(default=None),
    ) -> DashboardSummary:
        """Return aggregated dashboard statistics scoped to the visitor when provided."""
        runs = resolved_run_store.list_runs(visitor_id=x_visitor_id)
        total_runs = len(runs)
        completed_runs = sum(1 for r in runs if r.status == AgentRunStatus.COMPLETED)
        active_runs = sum(
            1 for r in runs if r.status in {AgentRunStatus.PENDING, AgentRunStatus.RUNNING}
        )
        failed_runs = sum(
            1
            for r in runs
            if r.status in _TERMINAL_RUN_STATUSES and r.status != AgentRunStatus.COMPLETED
        )

        total_verified = 0
        total_unverified = 0
        rates: list[float] = []
        recent_rows: list[DashboardRunSummary] = []

        for r in runs:
            report = resolved_qa_store.get_report(r.run_id)
            events = resolved_trace_store.get_events(r.run_id)
            metrics = compute_run_metrics(r, events)

            v_count = len(report.verified_bugs) if report else 0
            u_count = len(report.unverified_findings) if report else 0
            total_verified += v_count
            total_unverified += u_count
            if metrics.tool_calls_total > 0:
                rates.append(metrics.tool_success_rate)

            if len(recent_rows) < 10:
                recent_rows.append(
                    DashboardRunSummary(
                        run_id=r.run_id,
                        objective=r.objective,
                        target_url=str(r.target_url) if r.target_url else None,
                        status=r.status,
                        current_step=r.current_step,
                        total_tokens_used=r.total_tokens_used,
                        verified_bugs=v_count,
                        unverified_findings=u_count,
                        tool_success_rate=metrics.tool_success_rate,
                        created_at=r.created_at.isoformat(),
                        updated_at=r.updated_at.isoformat(),
                    )
                )

        avg_rate = round(sum(rates) / len(rates), 4) if rates else 0.0
        return DashboardSummary(
            total_runs=total_runs,
            completed_runs=completed_runs,
            active_runs=active_runs,
            failed_runs=failed_runs,
            total_verified_bugs=total_verified,
            total_unverified_findings=total_unverified,
            avg_tool_success_rate=avg_rate,
            recent_runs=recent_rows,
        )

    @application.post("/runs", response_model=StartRunResponse, status_code=202, tags=["runs"])
    async def start_run(
        req: StartRunRequest,
        request: Request,
        x_visitor_id: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None),
        authorization: str | None = Header(default=None),
    ) -> StartRunResponse:
        """Start an asynchronous QA agent run.

        Live Gemini runs require `API_AUTH_TOKEN` when configured; Offline Demo
        runs are open to visitors under tighter step/timeout bounds.
        """
        if req.mode == "live":
            _require_api_auth(x_api_key=x_api_key, authorization=authorization, token=None)

        client_host = request.client.host if request.client else "unknown"
        rate_limiter.check(client_host)

        origin = normalize_origin(req.target_url)
        if origin is None:
            raise HTTPException(
                status_code=400,
                detail="Invalid or disallowed target_url (must be http/https and not an SSRF target).",
            )

        if req.mode == "offline_demo":
            effective_steps = min(req.max_steps, 8, resolved_settings.agent_max_steps)
            effective_timeout = min(
                req.timeout_seconds, 60, resolved_settings.agent_run_timeout_seconds
            )
        else:
            effective_steps = min(req.max_steps, resolved_settings.agent_max_steps)
            effective_timeout = min(
                req.timeout_seconds, resolved_settings.agent_run_timeout_seconds
            )
        effective_tokens = req.max_total_tokens
        if resolved_settings.agent_max_total_tokens is not None:
            effective_tokens = (
                min(req.max_total_tokens, resolved_settings.agent_max_total_tokens)
                if req.max_total_tokens is not None
                else resolved_settings.agent_max_total_tokens
            )

        run_id = uuid4().hex
        logger.info("Starting QA run %s targeting origin %s", run_id, origin)
        allowed_origins = _expand_same_site_origins(origin)
        agent_cfg = AgentConfig(
            model=resolved_settings.gemini_model,
            temperature=resolved_settings.llm_temperature,
            max_steps=effective_steps,
            timeout_seconds=effective_timeout,
            max_total_tokens=effective_tokens,
            allowed_domains=allowed_origins,
        )
        initial_state = AgentRunState(
            run_id=run_id,
            visitor_id=x_visitor_id,
            objective=req.objective,
            target_url=req.target_url,  # type: ignore[arg-type]
            status=AgentRunStatus.PENDING,
            config=agent_cfg,
        )
        resolved_run_store.save(initial_state)

        cancel_event = asyncio.Event()
        active_cancellations[run_id] = cancel_event

        async def _execute_background() -> None:
            policy = BrowserSecurityPolicy(allowed_origins=allowed_origins)
            if req.mode == "offline_demo":
                llm: LLMClient | None = _build_offline_demo_llm(
                    req.target_url, resolved_settings.gemini_model
                )
            elif llm_client_factory is not None:
                llm = llm_client_factory(resolved_settings)
            else:
                llm = None
            try:
                async with BrowserSession(security_policy=policy) as session:
                    registry = ToolRegistry()
                    register_browser_tools(registry, session)
                    register_qa_tools(registry, resolved_qa_store, run_id)

                    async with AgentHarness(
                        settings=resolved_settings,
                        tool_registry=registry,
                        llm_client=llm,
                        execution_policy=ExecutionPolicy(allow_state_changing=True),
                        db_path=db_target,
                        stream_broker=resolved_broker,
                    ) as harness:
                        await harness.run_objective(
                            req.objective,
                            run_id=run_id,
                            visitor_id=x_visitor_id,
                            target_url=req.target_url,
                            config=agent_cfg,
                            system_instruction=build_qa_system_prompt(req.target_url),
                            cancel_event=cancel_event,
                            post_run_hook=lambda st, met: generate_qa_report(
                                st.run_id,
                                state=st,
                                metrics=met,
                                store=resolved_qa_store,
                                expected_features=req.expected_features,
                            ),
                        )
            except Exception as exc:
                failed_state = resolved_run_store.get(run_id) or initial_state
                failed_state.status = AgentRunStatus.FAILED
                failed_state.error = f"{type(exc).__name__}: {exc}"
                resolved_run_store.save(failed_state)
                if resolved_qa_store.get_report(run_id) is None:
                    events = resolved_trace_store.get_events(run_id)
                    metrics = compute_run_metrics(failed_state, events)
                    generate_qa_report(
                        run_id,
                        state=failed_state,
                        metrics=metrics,
                        store=resolved_qa_store,
                        expected_features=req.expected_features,
                    )
            finally:
                active_cancellations.pop(run_id, None)
                active_tasks.pop(run_id, None)

        active_tasks[run_id] = asyncio.create_task(_execute_background())
        return StartRunResponse(run_id=run_id, status=AgentRunStatus.PENDING)

    @application.post("/runs/{run_id}/cancel", response_model=CancelRunResponse, tags=["runs"])
    def cancel_run(
        run_id: str,
        x_visitor_id: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None),
        authorization: str | None = Header(default=None),
    ) -> CancelRunResponse:
        """Request cancellation of an active QA run."""
        state = resolved_run_store.get(run_id)
        if state is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        _authorize_visitor(state, x_visitor_id)
        if state.visitor_id is None:
            _require_api_auth(x_api_key=x_api_key, authorization=authorization, token=None)
        ev = active_cancellations.get(run_id)
        if ev is not None:
            ev.set()
            return CancelRunResponse(run_id=run_id, cancel_requested=True)
        return CancelRunResponse(run_id=run_id, cancel_requested=False)

    @application.get("/runs", response_model=list[AgentRunState], tags=["observability"])
    def list_runs(
        x_visitor_id: str | None = Header(default=None),
    ) -> list[AgentRunState]:
        """Retrieve persisted run history scoped to the visitor when provided."""
        return resolved_run_store.list_runs(visitor_id=x_visitor_id)

    @application.get("/runs/{run_id}", response_model=AgentRunState, tags=["observability"])
    def get_run_status(
        run_id: str,
        x_visitor_id: str | None = Header(default=None),
    ) -> AgentRunState:
        """Retrieve current status and state snapshot for a specific run."""
        state = resolved_run_store.get(run_id)
        if state is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        _authorize_visitor(state, x_visitor_id)
        return state

    @application.get(
        "/runs/{run_id}/traces",
        response_model=list[AgentEvent],
        tags=["observability"],
    )
    def get_run_traces(
        run_id: str,
        after_sequence: int = Query(default=0, ge=0),
        x_visitor_id: str | None = Header(default=None),
    ) -> list[AgentEvent]:
        """Retrieve chronological execution trace events for a specific run."""
        state = resolved_run_store.get(run_id)
        if state is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        _authorize_visitor(state, x_visitor_id)
        return resolved_trace_store.get_events(run_id, after_sequence=after_sequence)

    @application.get("/runs/{run_id}/metrics", response_model=RunMetrics, tags=["observability"])
    def get_run_metrics(
        run_id: str,
        x_visitor_id: str | None = Header(default=None),
    ) -> RunMetrics:
        """Retrieve aggregated execution metrics for a specific run."""
        state = resolved_run_store.get(run_id)
        if state is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        _authorize_visitor(state, x_visitor_id)
        events = resolved_trace_store.get_events(run_id)
        return compute_run_metrics(state, events)

    @application.get("/runs/{run_id}/stream", tags=["observability"])
    async def stream_run_events(
        run_id: str,
        request: Request,
        after_sequence: int = Query(default=0, ge=0),
        visitor_id: str | None = Query(default=None),
        x_visitor_id: str | None = Header(default=None),
        last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
    ) -> StreamingResponse:
        """Stream execution trace events in real time via Server-Sent Events (SSE)."""
        state = resolved_run_store.get(run_id)
        if state is not None:
            _authorize_visitor(state, x_visitor_id, visitor_id)
        resume_seq = after_sequence
        if last_event_id is not None:
            try:
                resume_seq = max(resume_seq, int(last_event_id))
            except ValueError:
                pass

        async def _event_generator() -> AsyncIterator[str]:
            last_seq = resume_seq
            saw_terminal = False

            # Replay persisted events after `resume_seq` so reconnects don't duplicate
            existing = resolved_trace_store.get_events(run_id, after_sequence=resume_seq)
            for ev in existing:
                if await request.is_disconnected():
                    return
                last_seq = max(last_seq, ev.sequence)
                yield _format_sse(ev)
                if ev.event_type in TERMINAL_EVENT_TYPES:
                    saw_terminal = True

            current_state = resolved_run_store.get(run_id)
            if saw_terminal or (
                current_state is not None and current_state.status in _TERMINAL_RUN_STATUSES
            ):
                return

            try:
                async for live_ev in resolved_broker.subscribe(run_id):
                    if await request.is_disconnected():
                        break
                    if live_ev.sequence <= last_seq:
                        continue
                    last_seq = live_ev.sequence
                    yield _format_sse(live_ev)
                    if live_ev.event_type in TERMINAL_EVENT_TYPES:
                        break
            except asyncio.CancelledError:
                return

        return StreamingResponse(
            _event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @application.get(
        "/runs/{run_id}/findings",
        response_model=list[BugFinding],
        tags=["evaluation"],
    )
    def get_run_findings(
        run_id: str,
        x_visitor_id: str | None = Header(default=None),
        x_session_token: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None),
        authorization: str | None = Header(default=None),
    ) -> list[BugFinding]:
        """Retrieve bug findings for an authorized run."""
        state = resolved_run_store.get(run_id)
        if state is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        _authorize_visitor(state, x_visitor_id)
        if authorized_tokens is not None or state.visitor_id is None:
            _authorize_run_access(
                run_id,
                x_session_token=x_session_token,
                x_api_key=x_api_key,
                authorization=authorization,
                token=None,
            )
        return resolved_qa_store.list_findings(run_id)

    @application.get(
        "/runs/{run_id}/report",
        response_model=QAReport,
        tags=["evaluation"],
    )
    def get_run_report(
        run_id: str,
        x_visitor_id: str | None = Header(default=None),
        x_session_token: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None),
        authorization: str | None = Header(default=None),
    ) -> QAReport:
        """Retrieve the generated QA report for an authorized run."""
        state = resolved_run_store.get(run_id)
        if state is not None:
            _authorize_visitor(state, x_visitor_id)
        if authorized_tokens is not None or (state is not None and state.visitor_id is None):
            _authorize_run_access(
                run_id,
                x_session_token=x_session_token,
                x_api_key=x_api_key,
                authorization=authorization,
                token=None,
            )
        report = resolved_qa_store.get_report(run_id)
        if report is None:
            raise HTTPException(status_code=404, detail=f"QA report for '{run_id}' not found.")
        return report

    @application.get(
        "/runs/{run_id}/screenshots/{filename}",
        tags=["evaluation"],
    )
    def get_run_screenshot(
        run_id: str,
        filename: str,
        visitor_id: str | None = Query(default=None),
        token: str | None = Query(default=None),
        x_visitor_id: str | None = Header(default=None),
        x_session_token: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None),
        authorization: str | None = Header(default=None),
    ) -> FileResponse:
        """Serve a screenshot only if owned by `run_id` and authorized."""
        if Path(filename).name != filename or ".." in filename:
            raise HTTPException(status_code=400, detail="Invalid screenshot filename.")

        state = resolved_run_store.get(run_id)
        if state is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        _authorize_visitor(state, x_visitor_id, visitor_id)
        if authorized_tokens is not None or state.visitor_id is None:
            _authorize_run_access(
                run_id,
                x_session_token=x_session_token,
                x_api_key=x_api_key,
                authorization=authorization,
                token=token,
            )

        allowed_paths: dict[str, Path] = {}
        for res in state.tool_results:
            if res.success and res.tool_name == "screenshot" and isinstance(res.output, dict):
                raw_path = res.output.get("path")
                if isinstance(raw_path, str):
                    p = Path(raw_path)
                    allowed_paths[p.name] = p

        for item in resolved_qa_store.list_evidence(run_id):
            if item.evidence_type == EvidenceType.SCREENSHOT:
                raw_path = item.data.get("screenshot_path")
                if isinstance(raw_path, str):
                    p = Path(raw_path)
                    allowed_paths[p.name] = p

        target = allowed_paths.get(filename)
        if target is None or not target.is_file():
            raise HTTPException(status_code=404, detail="Screenshot not found for this run.")
        return FileResponse(target, media_type="image/png", filename=filename)

    @application.get(
        "/evaluation",
        response_model=EvaluationSuiteResult,
        tags=["evaluation"],
    )
    def get_evaluation_results() -> EvaluationSuiteResult:
        """Return the latest saved Agent & Harness evaluation benchmark JSON."""
        target_file = evaluation_results_path or Path("benchmarks/evaluation_results.json")
        if not target_file.is_file():
            raise HTTPException(
                status_code=404,
                detail="Evaluation results not found. Run 'python scripts/run_evaluation.py' first.",
            )
        return EvaluationSuiteResult.model_validate_json(
            target_file.read_text(encoding="utf-8")
        )

    dist_dir = frontend_dist_dir or Path("frontend/dist")
    if dist_dir.is_dir() and (dist_dir / "index.html").is_file():
        assets_dir = dist_dir / "assets"
        if assets_dir.is_dir():
            application.mount(
                "/assets",
                StaticFiles(directory=str(assets_dir)),
                name="frontend-assets",
            )

        @application.get("/", include_in_schema=False)
        def serve_frontend_index() -> FileResponse:
            """Serve the compiled React SPA entrypoint in production."""
            return FileResponse(dist_dir / "index.html")

    return application


app = create_app()
