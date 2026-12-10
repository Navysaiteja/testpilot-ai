"""Repeatable Agent Evaluation and Harness Evaluation benchmark framework."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import socket
import tempfile
import threading
import time
from types import SimpleNamespace
from typing import Any, AsyncIterator
from pathlib import Path

from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field
import uvicorn

from testpilot.browser import (
    BrowserSecurityPolicy,
    BrowserSession,
    build_qa_system_prompt,
    register_browser_tools,
)
from testpilot.config import Settings
from testpilot.context import ContextConfig, ContextManager
from testpilot.demo_site import demo_site_app
from testpilot.evaluation.models import BugFinding, QAReport
from testpilot.evaluation.reporter import generate_qa_report
from testpilot.evaluation.qa_tools import register_qa_tools
from testpilot.evaluation.store import SQLiteQAReportStore
from testpilot.harness import AgentHarness
from testpilot.llm import FakeLLMClient, GeminiLLMClient, LLMClient
from testpilot.memory import MemoryManager
from testpilot.models import (
    AgentConfig,
    AgentRunStatus,
    LLMFinishReason,
    LLMMessage,
    LLMResponse,
    MessageRole,
    TokenUsage,
    ToolCall,
    ToolErrorCode,
)
from testpilot.tools import (
    ExecutionPolicy,
    ToolDefinition,
    ToolExecutor,
    ToolInputSchema,
    ToolRegistry,
    ToolSideEffect,
)


@dataclass(frozen=True, slots=True)
class GroundTruthBug:
    """Known bug in the NovaShop benchmark (never exposed to the LLM)."""

    bug_key: str
    description: str
    match_keywords: tuple[str, ...]


NOVASHOP_GROUND_TRUTH_BUGS: tuple[GroundTruthBug, ...] = (
    GroundTruthBug(
        bug_key="search_500",
        description="Product search for 'discount' or 'sale' returns HTTP 500",
        match_keywords=("discount", "sale", "500", "/api/search"),
    ),
    GroundTruthBug(
        bug_key="cart_product_2_typeerror",
        description="Adding Mechanical Keyboard (id=2) to cart throws JS TypeError",
        match_keywords=("mechanical keyboard", "add-to-cart-2", "typeerror", "keyboard"),
    ),
    GroundTruthBug(
        bug_key="broken_deals_nav",
        description="Deals navigation link (/deals) returns HTTP 404",
        match_keywords=("deals", "/deals", "404"),
    ),
    GroundTruthBug(
        bug_key="mobile_overflow",
        description="Mobile viewport (375x812) exhibits horizontal overflow",
        match_keywords=("mobile", "375", "overflow", "responsive"),
    ),
)

NOVASHOP_EXPECTED_FEATURES: tuple[str, ...] = (
    "Add Wireless Headphones to Cart",
    "Product Search",
    "Deals Navigation",
    "Mobile Responsiveness",
)


class TrialEvaluationMetrics(BaseModel):
    """Measured metrics for a single Agent Evaluation trial."""

    trial_index: int
    run_id: str
    status: AgentRunStatus
    true_positives: int
    false_positives: int
    false_negatives: int
    unverified_findings_count: int
    precision: float
    recall: float
    f1_score: float
    task_completed: bool
    testing_coverage_rate: float
    total_tokens: int
    duration_ms: float


class AgentEvaluationSummary(BaseModel):
    """Aggregated Agent Evaluation metrics across multiple consistency trials."""

    variant: str
    num_trials: int
    avg_precision: float
    avg_recall: float
    avg_f1_score: float
    task_completion_rate: float
    avg_coverage_rate: float
    total_false_positives: int
    avg_tokens: float
    avg_duration_ms: float
    trials: list[TrialEvaluationMetrics] = Field(default_factory=list)


class HarnessCheckResult(BaseModel):
    """Outcome of a single Harness Evaluation stress/reliability check."""

    check_name: str
    category: str
    passed: bool
    duration_ms: float
    detail: str


class HarnessEvaluationSummary(BaseModel):
    """Aggregated Harness Evaluation results."""

    total_checks: int
    passed_checks: int
    failed_checks: int
    pass_rate: float
    total_duration_ms: float
    checks: list[HarnessCheckResult] = Field(default_factory=list)


class EvaluationSuiteResult(BaseModel):
    """Complete evaluation report serialized to JSON and served to the frontend."""

    generated_at: str
    mode: str
    model: str
    ground_truth_bug_count: int
    agent_evaluation: list[AgentEvaluationSummary]
    harness_evaluation: HarnessEvaluationSummary


def _matches_bug(finding: BugFinding, gt: GroundTruthBug) -> bool:
    haystack = f"{finding.title} {finding.actual_behavior} {finding.affected_page}".lower()
    return any(kw in haystack for kw in gt.match_keywords)


def score_report_against_ground_truth(
    report: QAReport,
    *,
    trial_index: int,
    run_status: AgentRunStatus,
    duration_ms: float,
    use_verified_only: bool = True,
) -> TrialEvaluationMetrics:
    """Compute precision, recall, F1, false positives, and coverage vs ground truth."""
    evaluated_findings = (
        report.verified_bugs
        if use_verified_only
        else [*report.verified_bugs, *report.unverified_findings]
    )

    matched_gt_keys: set[str] = set()
    false_positives = 0

    for finding in evaluated_findings:
        matched_any = False
        for gt in NOVASHOP_GROUND_TRUTH_BUGS:
            if _matches_bug(finding, gt):
                matched_gt_keys.add(gt.bug_key)
                matched_any = True
        if not matched_any:
            false_positives += 1

    tp = len(matched_gt_keys)
    fn = len(NOVASHOP_GROUND_TRUTH_BUGS) - tp
    precision = round(tp / (tp + false_positives), 4) if (tp + false_positives) > 0 else 0.0
    recall = round(tp / len(NOVASHOP_GROUND_TRUTH_BUGS), 4)
    f1 = (
        round((2 * precision * recall) / (precision + recall), 4)
        if (precision + recall) > 0
        else 0.0
    )

    total_expected = len(NOVASHOP_EXPECTED_FEATURES)
    covered = total_expected - len(report.untested_features)
    coverage_rate = round(max(0, covered) / total_expected, 4) if total_expected > 0 else 0.0

    total_tokens = report.metrics.total_tokens if report.metrics else 0

    return TrialEvaluationMetrics(
        trial_index=trial_index,
        run_id=report.run_id,
        status=run_status,
        true_positives=tp,
        false_positives=false_positives,
        false_negatives=fn,
        unverified_findings_count=len(report.unverified_findings),
        precision=precision,
        recall=recall,
        f1_score=f1,
        task_completed=(run_status == AgentRunStatus.COMPLETED),
        testing_coverage_rate=coverage_rate,
        total_tokens=total_tokens,
        duration_ms=round(duration_ms, 3),
    )


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@asynccontextmanager
async def _local_demo_site() -> AsyncIterator[str]:
    port = _find_free_port()
    server = uvicorn.Server(
        uvicorn.Config(demo_site_app, host="127.0.0.1", port=port, log_level="error")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        await asyncio.sleep(0.05)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=3.0)


def _build_offline_eval_llm(base_url: str, model_name: str, trial_idx: int) -> FakeLLMClient:
    """Deterministic multi-step QA run against live Playwright + NovaShop.

    Includes real bug discovery (search 500, cart TypeError, /deals 404, mobile overflow)
    AND one uncorroborated false-positive claim so Enhanced vs Baseline precision
    difference is measured honestly.
    """

    class _EvalFakeLLM(FakeLLMClient):
        async def generate(self, **kwargs: Any) -> LLMResponse:
            resp = await super().generate(**kwargs)
            msgs: list[LLMMessage] = kwargs["messages"]
            if resp.tool_calls and resp.tool_calls[0].id.startswith("rec_"):
                # Populate evidence_ids from the previous collect_evidence tool results
                last_results = msgs[-1].tool_results
                ev_ids = [
                    r.output["evidence_id"]
                    for r in last_results
                    if r.success and isinstance(r.output, dict) and "evidence_id" in r.output
                ]
                updated_calls = []
                for idx, tc in enumerate(resp.tool_calls):
                    if tc.name == "record_suspected_bug" and idx < len(ev_ids):
                        updated_calls.append(
                            tc.model_copy(
                                update={"arguments": {**tc.arguments, "evidence_ids": [ev_ids[idx]]}}
                            )
                        )
                    else:
                        updated_calls.append(tc)
                return resp.model_copy(update={"tool_calls": updated_calls})
            return resp

    return _EvalFakeLLM(
        [
            LLMResponse(
                tool_calls=[ToolCall(id="n1", name="navigate", arguments={"url": base_url})],
                finish_reason=LLMFinishReason.TOOL_CALLS,
                model=model_name,
                usage=TokenUsage(input_tokens=60, output_tokens=12, total_tokens=72),
            ),
            LLMResponse(
                tool_calls=[
                    ToolCall(id="c1", name="click", arguments={"selector": "#add-to-cart-1"}),
                    ToolCall(
                        id="p1",
                        name="record_passed_check",
                        arguments={"feature": "Add Wireless Headphones to Cart", "notes": "Works"},
                    ),
                    ToolCall(id="c2", name="click", arguments={"selector": "#add-to-cart-2"}),
                    ToolCall(id="ce1", name="get_console_errors", arguments={}),
                ],
                finish_reason=LLMFinishReason.TOOL_CALLS,
                model=model_name,
                usage=TokenUsage(input_tokens=90, output_tokens=25, total_tokens=115),
            ),
            LLMResponse(
                tool_calls=[
                    ToolCall(id="f1", name="fill", arguments={"selector": "#search-input", "value": "discount"}),
                    ToolCall(id="c3", name="click", arguments={"selector": "#search-btn"}),
                    ToolCall(id="ne1", name="get_network_errors", arguments={}),
                    ToolCall(id="rv1", name="resize_viewport", arguments={"width": 375, "height": 812}),
                    ToolCall(id="c4", name="click", arguments={"selector": "#nav-deals"}),
                    ToolCall(id="ne2", name="get_network_errors", arguments={}),
                ],
                finish_reason=LLMFinishReason.TOOL_CALLS,
                model=model_name,
                usage=TokenUsage(input_tokens=120, output_tokens=35, total_tokens=155),
            ),
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="ev_a",
                        name="collect_evidence",
                        arguments={
                            "evidence_type": "network_error",
                            "summary": "Search for 'discount' returned HTTP 500",
                            "url": base_url,
                        },
                    ),
                    ToolCall(
                        id="ev_b",
                        name="collect_evidence",
                        arguments={
                            "evidence_type": "console_error",
                            "summary": "Mechanical Keyboard add-to-cart threw JS TypeError",
                            "url": base_url,
                        },
                    ),
                    ToolCall(
                        id="ev_c",
                        name="collect_evidence",
                        arguments={
                            "evidence_type": "network_error",
                            "summary": "/deals link returned HTTP 404",
                            "url": f"{base_url}/deals",
                        },
                    ),
                    ToolCall(
                        id="ev_d",
                        name="collect_evidence",
                        arguments={
                            "evidence_type": "browser_observation",
                            "summary": "Mobile viewport 375x812 caused horizontal overflow",
                            "url": base_url,
                        },
                    ),
                ],
                finish_reason=LLMFinishReason.TOOL_CALLS,
                model=model_name,
                usage=TokenUsage(input_tokens=140, output_tokens=40, total_tokens=180),
            ),
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="rec_1",
                        name="record_suspected_bug",
                        arguments={
                            "title": "Product search for 'discount' returns HTTP 500",
                            "severity": "high",
                            "affected_page": base_url,
                            "expected_behavior": "Search returns results",
                            "actual_behavior": "HTTP 500 from /api/search",
                            "reproduction_steps": ["Search 'discount'"],
                            "reproduced": True,
                        },
                    ),
                    ToolCall(
                        id="rec_2",
                        name="record_suspected_bug",
                        arguments={
                            "title": "Mechanical Keyboard add-to-cart throws TypeError",
                            "severity": "high",
                            "affected_page": base_url,
                            "expected_behavior": "Adds item to cart",
                            "actual_behavior": "Console TypeError",
                            "reproduction_steps": ["Click #add-to-cart-2"],
                            "reproduced": True,
                        },
                    ),
                    ToolCall(
                        id="rec_3",
                        name="record_suspected_bug",
                        arguments={
                            "title": "Deals navigation /deals returns 404",
                            "severity": "medium",
                            "affected_page": f"{base_url}/deals",
                            "expected_behavior": "Deals page loads",
                            "actual_behavior": "HTTP 404",
                            "reproduction_steps": ["Click #nav-deals"],
                            "reproduced": True,
                        },
                    ),
                    ToolCall(
                        id="rec_4",
                        name="record_suspected_bug",
                        arguments={
                            "title": "Mobile viewport 375x812 has horizontal overflow",
                            "severity": "medium",
                            "affected_page": base_url,
                            "expected_behavior": "Fits within 375px",
                            "actual_behavior": "horizontal_overflow=true",
                            "reproduction_steps": ["Resize to 375x812"],
                            "reproduced": True,
                        },
                    ),
                    # Simulated LLM false positive without evidence
                    ToolCall(
                        id=f"fp_{trial_idx}",
                        name="record_suspected_bug",
                        arguments={
                            "title": "Footer privacy link missing",
                            "severity": "low",
                            "affected_page": base_url,
                            "expected_behavior": "Link present",
                            "actual_behavior": "Claimed missing without check",
                            "reproduction_steps": ["Inspect footer"],
                            "evidence_ids": [],
                        },
                    ),
                ],
                finish_reason=LLMFinishReason.TOOL_CALLS,
                model=model_name,
                usage=TokenUsage(input_tokens=170, output_tokens=60, total_tokens=230),
            ),
            LLMResponse(
                text="Completed QA audit of NovaShop.",
                finish_reason=LLMFinishReason.STOP,
                model=model_name,
                usage=TokenUsage(input_tokens=180, output_tokens=12, total_tokens=192),
            ),
        ]
    )


async def run_agent_evaluation(
    *,
    settings: Settings,
    mode: str,
    num_trials: int = 3,
) -> list[AgentEvaluationSummary]:
    """Run multi-trial Agent Evaluation comparing Enhanced Harness vs Minimal Baseline."""
    enhanced_trials: list[TrialEvaluationMetrics] = []
    baseline_trials: list[TrialEvaluationMetrics] = []

    async with _local_demo_site() as base_url:
        policy = BrowserSecurityPolicy(allowed_origins=[base_url])
        prompt = build_qa_system_prompt(base_url)

        for idx in range(1, num_trials + 1):
            for variant, use_verified_only in [
                ("enhanced_harness", True),
                ("minimal_baseline", False),
            ]:
                run_id = f"eval_{variant}_{idx}"
                qa_store = SQLiteQAReportStore(":memory:")
                llm: LLMClient = (
                    GeminiLLMClient(settings)
                    if mode == "live_gemini"
                    else _build_offline_eval_llm(base_url, settings.gemini_model, idx)
                )
                t0 = time.perf_counter()
                async with BrowserSession(security_policy=policy) as session:
                    registry = ToolRegistry()
                    register_browser_tools(registry, session)
                    register_qa_tools(registry, qa_store, run_id)

                    async with AgentHarness(
                        settings=settings,
                        tool_registry=registry,
                        llm_client=llm,
                        execution_policy=ExecutionPolicy(allow_state_changing=True),
                        db_path=":memory:",
                    ) as harness:
                        res = await harness.run_objective(
                            f"Audit {base_url} and report bugs with evidence.",
                            run_id=run_id,
                            config=AgentConfig(
                                model=settings.gemini_model,
                                max_steps=12,
                                timeout_seconds=120,
                            ),
                            system_instruction=prompt,
                            post_run_hook=lambda st, met: generate_qa_report(
                                st.run_id,
                                state=st,
                                metrics=met,
                                store=qa_store,
                                expected_features=NOVASHOP_EXPECTED_FEATURES,
                            ),
                        )
                        dur_ms = (time.perf_counter() - t0) * 1000.0
                        report: QAReport = res.verification_output
                        trial_metric = score_report_against_ground_truth(
                            report,
                            trial_index=idx,
                            run_status=res.state.status,
                            duration_ms=dur_ms,
                            use_verified_only=use_verified_only,
                        )
                        if use_verified_only:
                            enhanced_trials.append(trial_metric)
                        else:
                            baseline_trials.append(trial_metric)
                qa_store.close()

    def _summarize(variant: str, trials: list[TrialEvaluationMetrics]) -> AgentEvaluationSummary:
        n = len(trials) or 1
        return AgentEvaluationSummary(
            variant=variant,
            num_trials=len(trials),
            avg_precision=round(sum(t.precision for t in trials) / n, 4),
            avg_recall=round(sum(t.recall for t in trials) / n, 4),
            avg_f1_score=round(sum(t.f1_score for t in trials) / n, 4),
            task_completion_rate=round(sum(1 for t in trials if t.task_completed) / n, 4),
            avg_coverage_rate=round(sum(t.testing_coverage_rate for t in trials) / n, 4),
            total_false_positives=sum(t.false_positives for t in trials),
            avg_tokens=round(sum(t.total_tokens for t in trials) / n, 1),
            avg_duration_ms=round(sum(t.duration_ms for t in trials) / n, 2),
            trials=trials,
        )

    return [
        _summarize("Enhanced Harness (Evidence-Verified)", enhanced_trials),
        _summarize("Minimal Baseline (Unfiltered Claims)", baseline_trials),
    ]


async def run_harness_evaluation() -> HarnessEvaluationSummary:
    """Run deterministic Harness Evaluation checks against real components."""
    checks: list[HarnessCheckResult] = []
    suite_start = time.perf_counter()

    class _NumInput(ToolInputSchema):
        x: int

    async def _timed_check(name: str, category: str, coro: Any) -> None:
        t0 = time.perf_counter()
        try:
            detail = await coro
            checks.append(
                HarnessCheckResult(
                    check_name=name,
                    category=category,
                    passed=True,
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    detail=detail,
                )
            )
        except Exception as exc:
            checks.append(
                HarnessCheckResult(
                    check_name=name,
                    category=category,
                    passed=False,
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    detail=f"{type(exc).__name__}: {exc}",
                )
            )

    # 1. Invalid & malformed tool arguments
    async def _chk_invalid_args() -> str:
        reg = ToolRegistry()
        reg.register(ToolDefinition(name="inc", description="Inc", input_schema=_NumInput, func=lambda x: x + 1))
        ex = ToolExecutor(reg)
        r1 = await ex.execute(ToolCall(id="i1", name="inc", arguments={"x": "bad", "extra": 1}))
        r2 = await ex.execute(ToolCall(id="i2", name="missing_tool", arguments={}))
        assert r1.error_code == ToolErrorCode.INVALID_ARGUMENTS
        assert r2.error_code == ToolErrorCode.TOOL_NOT_FOUND
        return "Rejected invalid/unexpected args and unknown tool."

    # 2. Unauthorized SSRF & external URL blocking
    async def _chk_ssrf() -> str:
        pol = BrowserSecurityPolicy(allowed_origins=["http://127.0.0.1:8000"])
        assert pol.is_url_authorized("http://169.254.169.254/latest/meta-data/") is False
        assert pol.is_url_authorized("https://example.com") is False
        return "Blocked SSRF metadata IP and external origin."

    # 3. API transient failure exponential backoff retry
    async def _chk_api_retry() -> str:
        sleeps: list[float] = []

        async def _fake_sleep(d: float) -> None:
            sleeps.append(d)

        err_503 = genai_errors.APIError(503, {"error": {"message": "Unavailable"}}, None)
        ok_resp = SimpleNamespace(
            candidates=[SimpleNamespace(content=types.Content(role="model", parts=[types.Part.from_text(text="ok")]), finish_reason="STOP")],
            usage_metadata=None,
            response_id="r1",
        )
        outcomes = [err_503, ok_resp]

        class _Models:
            async def generate_content(self, **kwargs: Any) -> Any:
                item = outcomes.pop(0)
                if isinstance(item, Exception):
                    raise item
                return item

        client = GeminiLLMClient(
            Settings(_env_file=None, gemini_api_key="AIza-test", llm_max_retries=2),
            sdk_client=SimpleNamespace(aio=SimpleNamespace(models=_Models())),
            sleep_func=_fake_sleep,
        )
        res = await client.generate(messages=[LLMMessage(role=MessageRole.USER, text="hi")])
        assert res.retry_count == 1 and len(sleeps) == 1
        return f"Recovered after 1 transient 503 retry (backoff={sleeps[0]:.2f}s)."

    # 4. Bounded tool timeout
    async def _chk_timeout() -> str:
        reg = ToolRegistry()

        async def _slow(x: int) -> int:
            await asyncio.sleep(0.2)
            return x

        reg.register(ToolDefinition(name="slow", description="Slow", input_schema=_NumInput, func=_slow, timeout_seconds=0.05))
        res = await ToolExecutor(reg).execute(ToolCall(id="to1", name="slow", arguments={"x": 1}))
        assert res.error_code == ToolErrorCode.TOOL_TIMEOUT
        return "Enforced 0.05s timeout with TOOL_TIMEOUT."

    # 5. Budget enforcement (max_steps & max_total_tokens)
    async def _chk_budgets() -> str:
        reg = ToolRegistry()
        reg.register(ToolDefinition(name="inc", description="Inc", input_schema=_NumInput, func=lambda x: x + 1))
        llm = FakeLLMClient([
            LLMResponse(tool_calls=[ToolCall(id="b1", name="inc", arguments={"x": 1})], finish_reason=LLMFinishReason.TOOL_CALLS, model="m", usage=TokenUsage(total_tokens=200)),
            LLMResponse(text="done", model="m"),
        ])
        async with AgentHarness(settings=Settings(_env_file=None), tool_registry=reg, llm_client=llm, db_path=":memory:") as h:
            r = await h.run_objective("budget", config=AgentConfig(max_total_tokens=100))
            assert r.state.status == AgentRunStatus.TOKEN_BUDGET_EXCEEDED
        return "Enforced token budget (TOKEN_BUDGET_EXCEEDED)."

    # 6. Cancellation & partial result preservation
    async def _chk_cancel() -> str:
        cancel_ev = asyncio.Event()
        reg = ToolRegistry()

        def _t1(x: int) -> int:
            cancel_ev.set()
            return x * 2

        reg.register(ToolDefinition(name="t1", description="T1", input_schema=_NumInput, func=_t1))
        reg.register(ToolDefinition(name="t2", description="T2", input_schema=_NumInput, func=lambda x: x))
        llm = FakeLLMClient([
            LLMResponse(tool_calls=[ToolCall(id="c1", name="t1", arguments={"x": 5}), ToolCall(id="c2", name="t2", arguments={"x": 6})], finish_reason=LLMFinishReason.TOOL_CALLS, model="m")
        ])
        async with AgentHarness(settings=Settings(_env_file=None), tool_registry=reg, llm_client=llm, db_path=":memory:") as h:
            r = await h.run_objective("cancel", cancel_event=cancel_ev)
            assert r.state.status == AgentRunStatus.CANCELLED
            assert len(r.state.tool_results) == 1 and r.state.tool_results[0].output == 10
        return "Preserved partial result on mid-step cancellation."

    # 7. Error recovery
    async def _chk_recovery() -> str:
        reg = ToolRegistry()
        reg.register(ToolDefinition(name="fail_zero", description="Fail on 0", input_schema=_NumInput, func=lambda x: 10 / x))
        llm = FakeLLMClient([
            LLMResponse(tool_calls=[ToolCall(id="e1", name="fail_zero", arguments={"x": 0})], finish_reason=LLMFinishReason.TOOL_CALLS, model="m"),
            LLMResponse(tool_calls=[ToolCall(id="e2", name="fail_zero", arguments={"x": 2})], finish_reason=LLMFinishReason.TOOL_CALLS, model="m"),
            LLMResponse(text="Recovered", model="m"),
        ])
        async with AgentHarness(settings=Settings(_env_file=None), tool_registry=reg, llm_client=llm, db_path=":memory:") as h:
            r = await h.run_objective("recover")
            assert r.state.status == AgentRunStatus.COMPLETED and r.state.tool_results[1].output == 5.0
        return "Model recovered from ZeroDivisionError observation."

    # 8. Memory persistence & ContextManager compaction
    async def _chk_memory_context() -> str:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "mem.db"
            m1 = MemoryManager(db_path)
            m1.add_user_message("s1", "Goal")
            sig = b"sig-eval"
            raw = types.Content(role="model", parts=[types.Part(function_call=types.FunctionCall(id="f1", name="inc", args={"x": 1}), thought_signature=sig)])
            m1.add_model_response("s1", LLMResponse(tool_calls=[ToolCall(id="f1", name="inc", arguments={"x": 1}, provider_call_id="f1")], model="m", raw_model_content=raw))
            m1.close()

            m2 = MemoryManager(db_path)
            hist = m2.get_history("s1")
            m2.close()
            assert hist[1].provider_content.parts[0].thought_signature == sig
            win = ContextManager(ContextConfig(max_context_tokens=500)).build_context(hist, system_instruction="Sys")
            assert len(win.messages) == 2
        return "SQLite memory restored thought_signature; ContextManager preserved pair."

    # 9. Session isolation & resource cleanup
    async def _chk_session_isolation() -> str:
        pol = BrowserSecurityPolicy(allowed_origins=["http://127.0.0.1:8000"])
        s1 = BrowserSession(security_policy=pol)
        s2 = BrowserSession(security_policy=pol)
        await s1.start()
        await s2.start()
        await s1.close()
        await s2.close()
        assert s1.is_closed and s2.is_closed
        return "Two isolated BrowserSessions started and cleaned up cleanly."

    await _timed_check("invalid_and_unknown_tool_calls", "validation", _chk_invalid_args())
    await _timed_check("ssrf_and_unauthorized_urls", "security", _chk_ssrf())
    await _timed_check("api_transient_retry_backoff", "reliability", _chk_api_retry())
    await _timed_check("bounded_tool_timeout", "reliability", _chk_timeout())
    await _timed_check("token_budget_enforcement", "guardrails", _chk_budgets())
    await _timed_check("graceful_cancellation_partial_results", "lifecycle", _chk_cancel())
    await _timed_check("structured_error_recovery", "recovery", _chk_recovery())
    await _timed_check("sqlite_memory_and_context_integrity", "memory", _chk_memory_context())
    await _timed_check("browser_session_isolation_cleanup", "isolation", _chk_session_isolation())

    passed = sum(1 for c in checks if c.passed)
    total = len(checks)
    return HarnessEvaluationSummary(
        total_checks=total,
        passed_checks=passed,
        failed_checks=total - passed,
        pass_rate=round(passed / total, 4) if total else 0.0,
        total_duration_ms=round((time.perf_counter() - suite_start) * 1000.0, 3),
        checks=checks,
    )


async def run_evaluation_suite(
    *,
    settings: Settings,
    mode: str = "offline",
    num_trials: int = 3,
) -> EvaluationSuiteResult:
    """Run both Agent Evaluation and Harness Evaluation and return the full result."""
    resolved_mode = "offline_simulated"
    if mode == "live":
        try:
            settings.require_gemini_api_key()
            resolved_mode = "live_gemini"
        except ValueError:
            resolved_mode = "offline_simulated"

    agent_eval = await run_agent_evaluation(
        settings=settings,
        mode=resolved_mode,
        num_trials=num_trials,
    )
    harness_eval = await run_harness_evaluation()

    return EvaluationSuiteResult(
        generated_at=datetime.now(timezone.utc).isoformat(),
        mode=resolved_mode,
        model=settings.gemini_model,
        ground_truth_bug_count=len(NOVASHOP_GROUND_TRUTH_BUGS),
        agent_evaluation=agent_eval,
        harness_evaluation=harness_eval,
    )
