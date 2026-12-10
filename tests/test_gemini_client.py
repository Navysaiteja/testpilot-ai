"""Deterministic offline tests for GeminiLLMClient, FakeLLMClient, and ToolExecutor integration."""

import asyncio
from types import SimpleNamespace
from typing import Any

from google.genai import errors as genai_errors
from google.genai import types
import pytest

from testpilot.config import Settings
from testpilot.llm import (
    FakeLLMClient,
    GeminiLLMClient,
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMModelNotFoundError,
    LLMQuotaExhaustedError,
    LLMRateLimitError,
    LLMResponseError,
    LLMTimeoutError,
    LLMTransientError,
)
from testpilot.models import (
    LLMFinishReason,
    LLMMessage,
    LLMResponse,
    MessageRole,
    TokenUsage,
    ToolCall,
    ToolErrorCode,
)
from testpilot.tools import ToolDefinition, ToolExecutor, ToolInputSchema, ToolRegistry
from testpilot.tools.demo_tools import build_demo_registry


class _FakeAsyncModels:
    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    async def generate_content(
        self,
        *,
        model: str,
        contents: Any,
        config: Any,
    ) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if not self._outcomes:
            raise RuntimeError("No more fake SDK outcomes.")
        next_item = self._outcomes.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        return next_item


def _make_sdk_client(outcomes: list[Any]) -> tuple[Any, _FakeAsyncModels]:
    models = _FakeAsyncModels(outcomes)
    sdk_client = SimpleNamespace(aio=SimpleNamespace(models=models))
    return sdk_client, models


def _make_settings(**overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "_env_file": None,
        "gemini_api_key": "AIza-fake-key-for-tests",
        "gemini_model": "gemini-3.8-flash",
        "gemini_fallback_model": None,
        "llm_max_retries": 2,
        "llm_timeout_seconds": 30,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _make_response(
    parts: list[types.Part],
    *,
    finish_reason: str = "STOP",
    usage: Any = None,
    response_id: str | None = "resp_1",
) -> Any:
    content = types.Content(role="model", parts=parts)
    candidate = SimpleNamespace(content=content, finish_reason=finish_reason)
    return SimpleNamespace(
        candidates=[candidate],
        usage_metadata=usage,
        response_id=response_id,
    )


def test_request_construction_disables_afc_and_includes_system_instruction() -> None:
    """GeminiLLMClient disables AFC, sets AUTO mode, and passes system instructions."""
    registry = build_demo_registry()
    tools = [t for t in registry.list_tools() if t.name == "add"]
    sdk_client, models = _make_sdk_client(
        [_make_response([types.Part.from_text(text="Hello")])]
    )
    client = GeminiLLMClient(_make_settings(), sdk_client=sdk_client)

    asyncio.run(
        client.generate(
            messages=[LLMMessage(role=MessageRole.USER, text="Hi")],
            tools=tools,
            system_instruction="Be concise.",
        )
    )

    assert len(models.calls) == 1
    req = models.calls[0]
    assert req["model"] == "gemini-3.8-flash"
    cfg: types.GenerateContentConfig = req["config"]
    assert cfg.system_instruction == "Be concise."
    assert cfg.automatic_function_calling is not None
    assert cfg.automatic_function_calling.disable is True
    assert cfg.tool_config is not None
    assert cfg.tool_config.function_calling_config is not None
    assert cfg.tool_config.function_calling_config.mode == types.FunctionCallingConfigMode.AUTO
    assert cfg.http_options is not None
    assert cfg.http_options.timeout == 30000
    assert cfg.http_options.retry_options is not None
    assert cfg.http_options.retry_options.attempts == 1


def test_function_call_does_not_auto_execute_python_function() -> None:
    """Receiving a Gemini function call must NEVER automatically invoke the Python callable."""
    invoked = False

    class SpyInput(ToolInputSchema):
        x: int

    def spy_fn(x: int) -> int:
        nonlocal invoked
        invoked = True
        return x * 2

    tool = ToolDefinition(name="spy", description="Spy tool", input_schema=SpyInput, func=spy_fn)
    fc_part = types.Part(
        function_call=types.FunctionCall(id="fc_1", name="spy", args={"x": 4})
    )
    sdk_client, _ = _make_sdk_client([_make_response([fc_part])])
    client = GeminiLLMClient(_make_settings(), sdk_client=sdk_client)

    resp = asyncio.run(
        client.generate(
            messages=[LLMMessage(role=MessageRole.USER, text="Run spy")],
            tools=[tool],
        )
    )

    assert invoked is False
    assert resp.finish_reason == LLMFinishReason.TOOL_CALLS
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "spy"
    assert resp.tool_calls[0].arguments == {"x": 4}
    assert resp.tool_calls[0].id == "fc_1"
    assert resp.tool_calls[0].provider_call_id == "fc_1"


def test_text_multiple_calls_mixed_and_thought_filtering() -> None:
    """Supports text+calls, multiple calls, synthetic IDs, and filters hidden thoughts."""
    parts = [
        types.Part(text="secret chain of thought", thought=True),
        types.Part.from_text(text="Let me calculate both."),
        types.Part(function_call=types.FunctionCall(name="add", args={"a": 1, "b": 2})),
        types.Part(
            function_call=types.FunctionCall(id="prov_2", name="multiply", args={"a": 3, "b": 4})
        ),
    ]
    sdk_client, _ = _make_sdk_client([_make_response(parts)])
    client = GeminiLLMClient(_make_settings(), sdk_client=sdk_client)

    resp = asyncio.run(client.generate(messages=[LLMMessage(role=MessageRole.USER, text="Calc")]))

    assert resp.text == "Let me calculate both."
    assert "secret chain of thought" not in (resp.text or "")
    assert len(resp.tool_calls) == 2

    first_call, second_call = resp.tool_calls
    assert first_call.provider_call_id is None
    assert first_call.id.startswith("corr_")
    assert second_call.provider_call_id == "prov_2"
    assert second_call.id == "prov_2"


def test_preserves_thought_signature_and_function_response_protocol() -> None:
    """Original model Content (with thought_signature) and FunctionResponse IDs are preserved."""
    sig = b"opaque-thought-signature-bytes"
    fc_part = types.Part(
        function_call=types.FunctionCall(id="fc_99", name="multiply", args={"a": 25, "b": 12}),
        thought_signature=sig,
    )
    first_sdk_resp = _make_response([fc_part])
    second_sdk_resp = _make_response([types.Part.from_text(text="300")])

    sdk_client, models = _make_sdk_client([first_sdk_resp, second_sdk_resp])
    client = GeminiLLMClient(_make_settings(), sdk_client=sdk_client)

    history: list[LLMMessage] = [
        LLMMessage(role=MessageRole.USER, text="Multiply 25 by 12"),
    ]
    resp1 = asyncio.run(client.generate(messages=history))

    # Preserve original model response verbatim and append tool observation
    registry = build_demo_registry()
    executor = ToolExecutor(registry)
    exec_result = asyncio.run(executor.execute(resp1.tool_calls[0]))
    exec_result = exec_result.model_copy(
        update={"metadata": {"provider_call_id": resp1.tool_calls[0].provider_call_id}}
    )

    history.append(
        LLMMessage(
            role=MessageRole.MODEL,
            text=resp1.text,
            tool_calls=resp1.tool_calls,
            provider_content=resp1.raw_model_content,
        )
    )
    history.append(LLMMessage(role=MessageRole.TOOL, tool_results=[exec_result]))

    resp2 = asyncio.run(client.generate(messages=history))
    assert resp2.text == "300"

    second_contents = models.calls[1]["contents"]
    assert len(second_contents) == 3
    # Turn 1: model content preserved with exact thought_signature
    preserved_model_content = second_contents[1]
    assert preserved_model_content.parts[0].thought_signature == sig
    # Turn 2: user role with FunctionResponse matching provider id
    tool_content = second_contents[2]
    assert tool_content.role == "user"
    fr = tool_content.parts[0].function_response
    assert fr.name == "multiply"
    assert fr.id == "fc_99"
    assert fr.response == {"result": 300.0}


def test_synthetic_id_not_injected_into_function_response() -> None:
    """When Gemini omits fc.id, FunctionResponse.id remains None."""
    client = GeminiLLMClient(_make_settings(), sdk_client=SimpleNamespace())
    exec_res = asyncio.run(
        ToolExecutor(build_demo_registry()).execute(
            ToolCall(id="corr_abc123", name="add", arguments={"a": 1, "b": 2})
        )
    )
    contents = client.build_contents([LLMMessage(role=MessageRole.TOOL, tool_results=[exec_res])])
    fr = contents[0].parts[0].function_response
    assert fr is not None
    assert fr.id is None
    assert fr.name == "add"
    assert fr.response == {"result": 3.0}


def test_token_usage_extraction_and_missing_metadata() -> None:
    """Extracts reported token counts and leaves missing counts as None."""
    usage = SimpleNamespace(
        prompt_token_count=100,
        candidates_token_count=20,
        total_token_count=150,
        thoughts_token_count=30,
        cached_content_token_count=None,
    )
    sdk_client, _ = _make_sdk_client(
        [
            _make_response([types.Part.from_text(text="ok")], usage=usage),
            _make_response([types.Part.from_text(text="no usage")], usage=None),
        ]
    )
    client = GeminiLLMClient(_make_settings(), sdk_client=sdk_client)

    r1 = asyncio.run(client.generate(messages=[LLMMessage(role=MessageRole.USER, text="1")]))
    assert r1.usage == TokenUsage(
        input_tokens=100,
        output_tokens=20,
        total_tokens=150,
        thinking_tokens=30,
        cached_tokens=None,
    )

    r2 = asyncio.run(client.generate(messages=[LLMMessage(role=MessageRole.USER, text="2")]))
    assert r2.usage == TokenUsage()


def test_finish_reasons_safety_max_tokens_empty_and_malformed_args() -> None:
    """Handles MAX_TOKENS, SAFETY, empty candidates, and malformed function args."""
    empty_resp = SimpleNamespace(candidates=[], usage_metadata=None, response_id=None, prompt_feedback=None)
    safety_resp = SimpleNamespace(
        candidates=[],
        usage_metadata=None,
        response_id=None,
        prompt_feedback=SimpleNamespace(block_reason="SAFETY"),
    )
    max_tok_resp = _make_response([types.Part.from_text(text="cut off")], finish_reason="MAX_TOKENS")
    bad_fc_resp = SimpleNamespace(
        candidates=[
            SimpleNamespace(
                content=SimpleNamespace(
                    role="model",
                    parts=[
                        SimpleNamespace(
                            text=None,
                            thought=False,
                            function_call=SimpleNamespace(name="add", args="not-a-dict"),
                        )
                    ],
                ),
                finish_reason="STOP",
            )
        ],
        usage_metadata=None,
        response_id="resp_bad",
    )

    sdk_client, _ = _make_sdk_client([empty_resp, safety_resp, max_tok_resp, bad_fc_resp])
    client = GeminiLLMClient(_make_settings(), sdk_client=sdk_client)
    msg = [LLMMessage(role=MessageRole.USER, text="test")]

    assert asyncio.run(client.generate(messages=msg)).finish_reason == LLMFinishReason.EMPTY
    assert asyncio.run(client.generate(messages=msg)).finish_reason == LLMFinishReason.SAFETY
    assert asyncio.run(client.generate(messages=msg)).finish_reason == LLMFinishReason.MAX_TOKENS

    with pytest.raises(LLMResponseError, match="malformed"):
        asyncio.run(client.generate(messages=msg))


def test_permanent_errors_are_not_retried() -> None:
    """Missing credentials, 401/403, 404, and quota exhaustion fail immediately without retry."""
    no_key_client = GeminiLLMClient(Settings(_env_file=None))
    with pytest.raises(LLMConfigurationError):
        asyncio.run(no_key_client.generate(messages=[LLMMessage(role=MessageRole.USER, text="hi")]))

    auth_err = genai_errors.APIError(401, {"error": {"message": "Invalid API key"}}, None)
    not_found_err = genai_errors.APIError(404, {"error": {"message": "Model not found"}}, None)
    quota_err = genai_errors.APIError(429, {"error": {"message": "Insufficient quota exhausted"}}, None)

    for err, expected_cls in [
        (auth_err, LLMAuthenticationError),
        (not_found_err, LLMModelNotFoundError),
        (quota_err, LLMQuotaExhaustedError),
    ]:
        sdk_client, models = _make_sdk_client([err, _make_response([types.Part.from_text(text="ok")])])
        client = GeminiLLMClient(_make_settings(llm_max_retries=3), sdk_client=sdk_client)
        with pytest.raises(expected_cls):
            asyncio.run(client.generate(messages=[LLMMessage(role=MessageRole.USER, text="hi")]))
        assert len(models.calls) == 1


def test_transient_errors_retry_with_bounded_backoff() -> None:
    """Transient 503, rate limit, and timeout errors retry up to llm_max_retries."""
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    rate_limit_resp = SimpleNamespace(headers={"Retry-After": "1.5"})
    rate_err = genai_errors.APIError(429, {"error": {"message": "Rate limit per minute"}}, rate_limit_resp)
    server_err = genai_errors.APIError(503, {"error": {"message": "Unavailable"}}, None)

    sdk_client, models = _make_sdk_client(
        [rate_err, server_err, _make_response([types.Part.from_text(text="recovered")])]
    )
    client = GeminiLLMClient(
        _make_settings(llm_max_retries=2),
        sdk_client=sdk_client,
        sleep_func=fake_sleep,
    )

    resp = asyncio.run(client.generate(messages=[LLMMessage(role=MessageRole.USER, text="hi")]))
    assert resp.text == "recovered"
    assert resp.retry_count == 2
    assert len(models.calls) == 3
    assert sleeps[0] == 1.5

    # Exceeding max_retries raises LLMTimeoutError / LLMTransientError
    sdk_fail, models_fail = _make_sdk_client([TimeoutError(), TimeoutError()])
    fail_client = GeminiLLMClient(
        _make_settings(llm_max_retries=1),
        sdk_client=sdk_fail,
        sleep_func=fake_sleep,
    )
    with pytest.raises(LLMTimeoutError):
        asyncio.run(fail_client.generate(messages=[LLMMessage(role=MessageRole.USER, text="hi")]))
    assert len(models_fail.calls) == 2


def test_fallback_model_used_when_primary_exhausts_503() -> None:
    """Falls back to gemini_fallback_model if primary model fails with 503."""
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    err_503 = genai_errors.APIError(503, {"error": {"message": "Unavailable"}}, None)
    ok_resp = _make_response([types.Part.from_text(text="from fallback")])
    called_models: list[str] = []

    class _FallbackModels:
        def __init__(self) -> None:
            self._items = [err_503, err_503, ok_resp]

        async def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
            called_models.append(model)
            item = self._items.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

    sdk_client = SimpleNamespace(aio=SimpleNamespace(models=_FallbackModels()))
    client = GeminiLLMClient(
        _make_settings(
            gemini_model="gemini-3.8-flash",
            gemini_fallback_model="gemini-3.5-flash-lite",
            llm_max_retries=1,
        ),
        sdk_client=sdk_client,
        sleep_func=fake_sleep,
    )

    resp = asyncio.run(client.generate(messages=[LLMMessage(role=MessageRole.USER, text="hi")]))
    assert resp.text == "from fallback"
    assert resp.model == "gemini-3.5-flash-lite"
    assert resp.provider_metadata.get("fallback_used") is True
    assert called_models == ["gemini-3.8-flash", "gemini-3.8-flash", "gemini-3.5-flash-lite"]


def test_offline_tool_executor_integration_with_fake_client() -> None:
    """FakeLLMClient + ToolExecutor handle invalid args and unknown tools cleanly."""
    registry = build_demo_registry()
    executor = ToolExecutor(registry)
    fake = FakeLLMClient(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(id="c1", name="unknown_tool", arguments={}),
                    ToolCall(id="c2", name="multiply", arguments={"a": 25, "b": "bad"}),
                ],
                finish_reason=LLMFinishReason.TOOL_CALLS,
                model="gemini-3.8-flash",
            )
        ]
    )

    resp = asyncio.run(
        fake.generate(
            messages=[LLMMessage(role=MessageRole.USER, text="Test")],
            tools=registry.list_tools(),
        )
    )
    assert resp.provider_metadata.get("simulated") is True

    r1 = asyncio.run(executor.execute(resp.tool_calls[0]))
    r2 = asyncio.run(executor.execute(resp.tool_calls[1]))
    assert r1.error_code == ToolErrorCode.TOOL_NOT_FOUND
    assert r2.error_code == ToolErrorCode.INVALID_ARGUMENTS
