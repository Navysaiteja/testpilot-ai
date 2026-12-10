"""Tests for token usage, batch form filling, context compaction, and quota optimizations."""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from google.genai import errors as genai_errors

from testpilot.browser.session import BrowserSecurityPolicy, BrowserSession
from testpilot.browser.tools import register_browser_tools
from testpilot.config import Settings
from testpilot.context.manager import ContextConfig, ContextManager, estimate_tools_tokens
from testpilot.demo_site import demo_site_app
from testpilot.evaluation import SQLiteQAReportStore, generate_qa_report
from testpilot.evaluation.qa_tools import register_qa_tools
from testpilot.harness import AgentHarness
from testpilot.llm import (
    FakeLLMClient,
    GeminiLLMClient,
    LLMQuotaExhaustedError,
    LLMRateLimitError,
)
from testpilot.models import (
    AgentConfig,
    AgentRunStatus,
    LLMFinishReason,
    LLMMessage,
    LLMResponse,
    MessageRole,
    TokenUsage,
    ToolCall,
    ToolExecutionResult,
)
from testpilot.tools import ExecutionPolicy, ToolExecutor, ToolRegistry
from tests.test_api_runs import _demo_site


class _FakeModels:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[str] = []

    async def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
        self.calls.append(model)
        return await self._handler(model, contents, config)


def _fake_sdk(handler: Any) -> SimpleNamespace:
    models = _FakeModels(handler)
    return SimpleNamespace(aio=SimpleNamespace(models=models), _models=models)


def _text_response(text: str, total_tokens: int = 100) -> SimpleNamespace:
    return SimpleNamespace(
        response_id="resp_1",
        candidates=[
            SimpleNamespace(
                content=SimpleNamespace(role="model", parts=[SimpleNamespace(text=text, function_call=None)]),
                finish_reason="STOP",
            )
        ],
        usage_metadata=SimpleNamespace(
            prompt_token_count=total_tokens - 10,
            candidates_token_count=10,
            total_token_count=total_tokens,
        ),
    )


def test_batch_fill_form_and_compact_inspect_page(tmp_path: Path) -> None:
    """fill_form batches fill+submit in one call and inspect_page omits bloated fields."""

    async def _run() -> None:
        async with _demo_site() as base_url:
            policy = BrowserSecurityPolicy(allowed_origins=[base_url])
            async with BrowserSession(
                security_policy=policy,
                screenshot_dir=tmp_path / "shots",
            ) as session:
                registry = ToolRegistry()
                register_browser_tools(registry, session)
                executor = ToolExecutor(registry, policy=ExecutionPolicy(allow_state_changing=True))

                nav = await executor.execute(
                    ToolCall(id="n1", name="navigate", arguments={"url": base_url})
                )
                assert nav.success is True

                insp = await executor.execute(
                    ToolCall(id="i1", name="inspect_page", arguments={})
                )
                assert insp.success is True
                assert "injection_signals_detected" not in insp.output
                assert "untrusted_content_notice" not in insp.output
                for el in insp.output["interactive_elements"]:
                    assert "box" not in el

                batch = await executor.execute(
                    ToolCall(
                        id="f1",
                        name="fill_form",
                        arguments={
                            "fields": [{"selector": "#search-input", "value": "discount"}],
                            "submit_selector": "#search-btn",
                        },
                    )
                )
                assert batch.success is True
                assert batch.output["filled"] == ["#search-input"]
                assert batch.output["submitted"] == "#search-btn"

                net = await executor.execute(
                    ToolCall(id="net1", name="get_network_errors", arguments={})
                )
                assert any(e["status"] == 500 for e in net.output["network_errors"])

    asyncio.run(_run())


def test_context_manager_includes_tool_schemas_and_preserves_findings() -> None:
    """ContextManager counts tool schema tokens and summarizes omitted findings/URLs."""
    registry = ToolRegistry()
    # Register a dummy browser session isn't needed; use register_qa_tools with temp store
    from testpilot.evaluation import SQLiteQAReportStore
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        store = SQLiteQAReportStore(Path(td) / "ctx.db")
        try:
            register_qa_tools(registry, store, "run_1")
            tools = registry.list_tools()
            tool_tokens = estimate_tools_tokens(tools)
            assert tool_tokens > 0

            history = [
                LLMMessage(role=MessageRole.USER, text="Test the site thoroughly."),
                LLMMessage(
                    role=MessageRole.MODEL,
                    tool_calls=[
                        ToolCall(
                            id="c1",
                            name="record_suspected_bug",
                            arguments={"title": "Search 500 error", "severity": "high"},
                        )
                    ],
                ),
                LLMMessage(
                    role=MessageRole.TOOL,
                    tool_results=[
                        ToolExecutionResult(
                            tool_call_id="c1",
                            tool_name="record_suspected_bug",
                            success=True,
                            output={"url": "http://127.0.0.1:8001/search", "status": "suspected"},
                        )
                    ],
                ),
                LLMMessage(
                    role=MessageRole.MODEL,
                    tool_calls=[ToolCall(id="c2", name="collect_evidence", arguments={"note": "shot"})],
                ),
                LLMMessage(
                    role=MessageRole.TOOL,
                    tool_results=[
                        ToolExecutionResult(
                            tool_call_id="c2",
                            tool_name="collect_evidence",
                            success=True,
                            output={"ok": True, "padding": "x" * 600},
                        )
                    ],
                ),
            ]

            cm = ContextManager(ContextConfig(max_context_tokens=tool_tokens + 260, min_recent_units=1))
            window = cm.build_context(
                history,
                system_instruction="You are TestPilot AI.",
                tools=tools,
            )
            assert window.tool_schema_tokens == tool_tokens
            assert window.estimated_tokens > tool_tokens
            assert window.was_compacted is True
            assert window.system_instruction is not None
            assert "Search 500 error" in window.system_instruction
            assert "http://127.0.0.1:8001/search" in window.system_instruction
            # Goal + latest (MODEL, TOOL) pair preserved intact
            assert window.messages[0].role == MessageRole.USER
            assert window.messages[-2].role == MessageRole.MODEL
            assert window.messages[-1].role == MessageRole.TOOL
        finally:
            store.close()


def test_gemini_distinguishes_rpm_tpm_rpd_and_caches_model_cooldown() -> None:
    """Gemini client distinguishes RPM/TPM/RPD details and skips cooled-down primary models."""
    settings = Settings(
        _env_file=None,
        gemini_api_key="test-key",  # type: ignore[arg-type]
        gemini_model="gemini-primary-unavailable",
        gemini_fallback_model="gemini-fallback-ok",
        llm_max_retries=2,
        llm_rpm_limit=None,
        llm_tpm_limit=None,
        llm_model_cooldown_seconds=300.0,
    )

    now = [100.0]

    async def _no_sleep(_sec: float) -> None:
        return None

    async def _handler(model: str, _contents: Any, _config: Any) -> Any:
        if model == "gemini-primary-unavailable":
            raise genai_errors.APIError(404, {"error": {"message": "Model not found"}})
        return _text_response("ok from fallback")

    sdk = _fake_sdk(_handler)
    client = GeminiLLMClient(
        settings,
        sdk_client=sdk,
        sleep_func=_no_sleep,
        monotonic_func=lambda: now[0],
    )

    async def _run() -> None:
        # First call hits primary (404), falls back immediately, and puts primary in cooldown
        r1 = await client.generate(messages=[LLMMessage(role=MessageRole.USER, text="hi")])
        assert r1.model == "gemini-fallback-ok"
        assert sdk._models.calls == ["gemini-primary-unavailable", "gemini-fallback-ok"]

        # Second call skips primary completely!
        sdk._models.calls.clear()
        r2 = await client.generate(messages=[LLMMessage(role=MessageRole.USER, text="hi again")])
        assert r2.model == "gemini-fallback-ok"
        assert sdk._models.calls == ["gemini-fallback-ok"]

    asyncio.run(_run())

    # Verify RPM, TPM, and RPD classification preserves original detail
    from testpilot.llm.gemini_client import _classify_sdk_error

    rpm_err = _classify_sdk_error(
        genai_errors.APIError(429, {"error": {"message": "Too many requests per minute (RPM)"}})
    )
    assert isinstance(rpm_err, LLMRateLimitError)
    assert rpm_err.quota_dimension == "RPM"
    assert "RPM" in str(rpm_err)

    tpm_err = _classify_sdk_error(
        genai_errors.APIError(429, {"error": {"message": "Input tokens per minute (TPM) exceeded"}})
    )
    assert isinstance(tpm_err, LLMRateLimitError)
    assert tpm_err.quota_dimension == "TPM"
    assert "TPM" in str(tpm_err)

    rpd_err = _classify_sdk_error(
        genai_errors.APIError(429, {"error": {"message": "Daily quota requests per day (RPD) exhausted"}})
    )
    assert isinstance(rpd_err, LLMQuotaExhaustedError)
    assert rpd_err.quota_dimension == "RPD"
    assert "RPD" in str(rpd_err)


def test_gemini_rpm_throttling_and_partial_report_on_quota_limit(tmp_path: Path) -> None:
    """RPM throttling sleeps when window is full, and partial QA reports survive quota limits."""
    slept: list[float] = []
    now = [1000.0]

    async def _fake_sleep(sec: float) -> None:
        slept.append(sec)
        now[0] += sec

    settings = Settings(
        _env_file=None,
        gemini_api_key="test-key",  # type: ignore[arg-type]
        gemini_model="gemini-3.8-flash",
        gemini_fallback_model=None,
        llm_rpm_limit=1,
        llm_tpm_limit=None,
    )
    sdk = _fake_sdk(lambda _m, _c, _cfg: asyncio.sleep(0, result=_text_response("ok", total_tokens=50)))
    client = GeminiLLMClient(
        settings,
        sdk_client=sdk,
        sleep_func=_fake_sleep,
        monotonic_func=lambda: now[0],
    )

    async def _run_throttle() -> None:
        await client.generate(messages=[LLMMessage(role=MessageRole.USER, text="1")])
        await client.generate(messages=[LLMMessage(role=MessageRole.USER, text="2")])

    asyncio.run(_run_throttle())
    assert len(slept) == 1
    assert slept[0] >= 59.0

    # Verify partial report preservation when LLM hits quota mid-run
    class _QuotaMidRunLLM(FakeLLMClient):
        def __init__(self) -> None:
            super().__init__([])
            self.step = 0

        async def generate(self, **kwargs: Any) -> LLMResponse:
            self.step += 1
            if self.step == 1:
                return LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="q1",
                            name="record_suspected_bug",
                            arguments={
                                "title": "Cart button fails",
                                "severity": "high",
                                "affected_page": "http://127.0.0.1:8001/",
                                "expected_behavior": "Adds item to cart",
                                "actual_behavior": "Throws JS error",
                                "reproduction_steps": ["Click add to cart"],
                            },
                        )
                    ],
                    finish_reason=LLMFinishReason.TOOL_CALLS,
                    model="gemini-3.8-flash",
                    usage=TokenUsage(input_tokens=40, output_tokens=15, total_tokens=55),
                )
            raise LLMRateLimitError("Gemini API rate limit exceeded (RPM)", quota_dimension="RPM")

    db_file = tmp_path / "partial.db"
    qa_store = SQLiteQAReportStore(db_file)
    registry = ToolRegistry()
    register_qa_tools(registry, qa_store, "partial_run")

    async def _run_partial() -> None:
        async with AgentHarness(
            settings=Settings(_env_file=None, database_url=f"sqlite:///{db_file}"),
            tool_registry=registry,
            llm_client=_QuotaMidRunLLM(),
            execution_policy=ExecutionPolicy(allow_state_changing=True),
            db_path=db_file,
        ) as harness:
            result = await harness.run_objective(
                "Test cart",
                run_id="partial_run",
                config=AgentConfig(model="gemini-3.8-flash", max_steps=10),
                post_run_hook=lambda st, met: generate_qa_report(
                    st.run_id, state=st, metrics=met, store=qa_store
                ),
            )
            assert result.state.status == AgentRunStatus.FAILED
            assert "Partial run halted" in (result.state.summary or "")
            assert result.verification_output is not None
            assert result.verification_output.testing_coverage["partial_report"] is True
            assert len(qa_store.list_findings("partial_run")) == 1

    try:
        asyncio.run(_run_partial())
    finally:
        qa_store.close()
