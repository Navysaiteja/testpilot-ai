"""Google Gemini LLM client using the official `google-genai` SDK."""

import asyncio
from collections import deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
import random
import time
from typing import Any
from uuid import uuid4

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from testpilot.config import Settings
from testpilot.context.manager import estimate_text_tokens, estimate_tools_tokens
from testpilot.llm.client import LLMClient
from testpilot.llm.errors import (
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMError,
    LLMModelNotFoundError,
    LLMQuotaExhaustedError,
    LLMRateLimitError,
    LLMResponseError,
    LLMTimeoutError,
    LLMTransientError,
)
from testpilot.llm.gemini_schema import to_gemini_tool
from testpilot.models import (
    LLMFinishReason,
    LLMMessage,
    LLMResponse,
    MessageRole,
    TokenUsage,
    ToolCall,
    ToolExecutionResult,
)
from testpilot.tools.definition import ToolDefinition


def _extract_retry_after(exc: genai_errors.APIError) -> float | None:
    """Extract a numeric Retry-After delay in seconds from an SDK APIError, if present."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw is None:
        return None
    try:
        delay = float(raw)
        return delay if delay >= 0 else None
    except (TypeError, ValueError):
        return None


def _detect_quota_dimension(message: str) -> str | None:
    """Distinguish Gemini RPM, TPM, and RPD quota dimensions from error text."""
    lowered = message.lower()
    if any(tok in lowered for tok in ("per day", "requests per day", "rpd", "daily")):
        return "RPD"
    if any(tok in lowered for tok in ("tokens per minute", "tpm", "token limit", "input_token")):
        return "TPM"
    if any(tok in lowered for tok in ("requests per minute", "rpm", "per minute", "rate limit")):
        return "RPM"
    return None


def _sanitize_provider_detail(message: str, *, max_len: int = 240) -> str:
    cleaned = " ".join(message.split())
    if len(cleaned) > max_len:
        return cleaned[: max_len - 3] + "..."
    return cleaned


def _classify_sdk_error(exc: Exception) -> LLMError:
    """Map an SDK or transport exception into a structured `LLMError`."""
    if isinstance(exc, LLMError):
        return exc
    if isinstance(exc, TimeoutError):
        return LLMTimeoutError("Gemini API request timed out.")
    if isinstance(exc, (ConnectionError, OSError)):
        return LLMTransientError(f"Network error communicating with Gemini API: {type(exc).__name__}")

    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        message = getattr(exc, "message", None) or str(exc)
        lowered = message.lower()

        if code in (401, 403):
            return LLMAuthenticationError(
                "Gemini API authentication or authorization failed.",
                status_code=code,
            )
        if code == 404:
            return LLMModelNotFoundError(
                f"Gemini model not found or unavailable: {message}",
                status_code=404,
            )
        if code == 429:
            dimension = _detect_quota_dimension(message)
            detail = _sanitize_provider_detail(message)
            if dimension == "RPD" or (
                "quota" in lowered and dimension not in ("RPM", "TPM")
            ):
                dim_label = f" ({dimension})" if dimension else ""
                return LLMQuotaExhaustedError(
                    f"Gemini API quota exhausted{dim_label}: {detail}",
                    status_code=429,
                    quota_dimension=dimension,
                    provider_detail=detail,
                )
            dim_label = f" ({dimension})" if dimension else ""
            return LLMRateLimitError(
                f"Gemini API rate limit exceeded{dim_label}: {detail}",
                status_code=429,
                retry_after_seconds=_extract_retry_after(exc),
                quota_dimension=dimension,
                provider_detail=detail,
            )
        if code is not None and 500 <= code < 600:
            return LLMTransientError(
                f"Gemini API server error (HTTP {code}).",
                status_code=code,
            )
        return LLMResponseError(
            f"Gemini API rejected the request (HTTP {code}): {message}",
            error_code="LLM_API_ERROR",
        )

    return LLMResponseError(f"Unexpected Gemini client error: {type(exc).__name__}: {exc}")


def _map_finish_reason(raw_reason: Any, *, has_tool_calls: bool) -> LLMFinishReason:
    """Map a Gemini candidate finish reason to `LLMFinishReason`."""
    if raw_reason is None:
        return LLMFinishReason.TOOL_CALLS if has_tool_calls else LLMFinishReason.STOP
    name = getattr(raw_reason, "name", None) or str(raw_reason).upper()
    if "MAX_TOKENS" in name:
        return LLMFinishReason.MAX_TOKENS
    if any(tag in name for tag in ("SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED", "SPII")):
        return LLMFinishReason.SAFETY
    if "STOP" in name:
        return LLMFinishReason.TOOL_CALLS if has_tool_calls else LLMFinishReason.STOP
    return LLMFinishReason.OTHER


def _extract_usage(response: Any) -> TokenUsage:
    """Extract `TokenUsage` from Gemini `usage_metadata` without inventing missing fields."""
    usage_meta = getattr(response, "usage_metadata", None)
    if usage_meta is None:
        return TokenUsage()
    return TokenUsage(
        input_tokens=getattr(usage_meta, "prompt_token_count", None),
        output_tokens=getattr(usage_meta, "candidates_token_count", None),
        total_tokens=getattr(usage_meta, "total_token_count", None),
        thinking_tokens=getattr(usage_meta, "thoughts_token_count", None),
        cached_tokens=getattr(usage_meta, "cached_content_token_count", None),
    )


def _tool_result_to_part(result: ToolExecutionResult) -> types.Part:
    """Convert a `ToolExecutionResult` into a Gemini `FunctionResponse` part."""
    if result.success:
        payload: dict[str, Any] = {"result": result.output}
    else:
        payload = {
            "error": result.error or "Tool execution failed.",
            "error_code": result.error_code.value if result.error_code else None,
        }

    provider_call_id = result.metadata.get("provider_call_id")
    return types.Part(
        function_response=types.FunctionResponse(
            id=provider_call_id,
            name=result.tool_name,
            response=payload,
        )
    )


class GeminiLLMClient(LLMClient):
    """`LLMClient` backed by Google's `google-genai` SDK with manual tool calling."""

    def __init__(
        self,
        settings: Settings,
        *,
        sdk_client: Any | None = None,
        sleep_func: Callable[[float], Awaitable[None]] = asyncio.sleep,
        monotonic_func: Callable[[], float] = time.monotonic,
    ) -> None:
        self._settings = settings
        self._sdk_client = sdk_client
        self._sleep = sleep_func
        self._monotonic = monotonic_func
        self._request_timestamps: deque[float] = deque()
        self._token_events: deque[tuple[float, int]] = deque()
        self._model_cooldown_until: dict[str, float] = {}

    def _get_sdk_client(self) -> Any:
        """Lazily initialize the `genai.Client` only when a real call is made."""
        if self._sdk_client is not None:
            return self._sdk_client
        try:
            api_key = self._settings.require_gemini_api_key()
        except ValueError as exc:
            raise LLMConfigurationError(str(exc)) from exc

        http_options = types.HttpOptions(
            timeout=self._settings.llm_timeout_seconds * 1000,
            retry_options=types.HttpRetryOptions(attempts=1),
        )
        self._sdk_client = genai.Client(api_key=api_key, http_options=http_options)
        return self._sdk_client

    def build_contents(self, messages: Sequence[LLMMessage]) -> list[types.Content]:
        """Convert normalized `LLMMessage` history into Gemini `types.Content` items."""
        contents: list[types.Content] = []
        for msg in messages:
            if msg.role == MessageRole.SYSTEM:
                continue

            if msg.role == MessageRole.USER:
                contents.append(
                    types.Content(
                        role="user",
                        parts=[types.Part.from_text(text=msg.text or "")],
                    )
                )
                continue

            if msg.role == MessageRole.MODEL:
                # Preserve original SDK Content verbatim (including thought_signatures).
                if msg.provider_content is not None:
                    contents.append(msg.provider_content)
                    continue

                parts: list[types.Part] = []
                if msg.text:
                    parts.append(types.Part.from_text(text=msg.text))
                for tc in msg.tool_calls:
                    parts.append(
                        types.Part(
                            function_call=types.FunctionCall(
                                id=tc.provider_call_id,
                                name=tc.name,
                                args=tc.arguments,
                            )
                        )
                    )
                contents.append(types.Content(role="model", parts=parts))
                continue

            if msg.role == MessageRole.TOOL:
                tool_parts = [_tool_result_to_part(res) for res in msg.tool_results]
                contents.append(types.Content(role="user", parts=tool_parts))
                continue

        return contents

    def build_config(
        self,
        *,
        tools: Sequence[ToolDefinition] = (),
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> types.GenerateContentConfig:
        """Build `GenerateContentConfig` with automatic function calling disabled."""
        resolved_temp = (
            temperature if temperature is not None else self._settings.llm_temperature
        )
        resolved_max_tokens = (
            max_output_tokens
            if max_output_tokens is not None
            else self._settings.llm_max_output_tokens
        )

        gemini_tools = [to_gemini_tool(tools)] if tools else None
        tool_config = (
            types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(
                    mode=types.FunctionCallingConfigMode.AUTO
                )
            )
            if tools
            else None
        )

        return types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=resolved_temp,
            max_output_tokens=resolved_max_tokens,
            tools=gemini_tools,
            tool_config=tool_config,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                disable=True
            ),
            http_options=types.HttpOptions(
                timeout=self._settings.llm_timeout_seconds * 1000,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )

    def _compute_backoff(self, attempt: int, error: LLMError) -> float:
        """Compute bounded exponential backoff with jitter, respecting Retry-After."""
        if isinstance(error, LLMRateLimitError) and error.retry_after_seconds is not None:
            return min(error.retry_after_seconds, 30.0)
        base_delay = min(0.5 * (2**attempt), 16.0)
        jitter = random.uniform(0.0, 0.25 * base_delay)
        return base_delay + jitter

    def _normalize_response(
        self,
        raw_response: Any,
        *,
        model: str,
        duration_ms: float,
        retry_count: int,
    ) -> LLMResponse:
        """Normalize a Gemini `GenerateContentResponse` into `LLMResponse`."""
        usage = _extract_usage(raw_response)
        response_id = getattr(raw_response, "response_id", None)
        candidates = getattr(raw_response, "candidates", None) or []

        if not candidates:
            prompt_feedback = getattr(raw_response, "prompt_feedback", None)
            block_reason = getattr(prompt_feedback, "block_reason", None)
            finish_reason = (
                LLMFinishReason.SAFETY if block_reason is not None else LLMFinishReason.EMPTY
            )
            return LLMResponse(
                text=None,
                tool_calls=[],
                finish_reason=finish_reason,
                model=model,
                usage=usage,
                duration_ms=duration_ms,
                retry_count=retry_count,
                provider_response_id=response_id,
                provider_metadata={"block_reason": str(block_reason)} if block_reason else {},
            )

        candidate = candidates[0]
        content = getattr(candidate, "content", None)
        parts = getattr(content, "parts", None) or []

        text_segments: list[str] = []
        tool_calls: list[ToolCall] = []

        for part in parts:
            # Never expose hidden model thinking text.
            if getattr(part, "thought", False):
                continue

            part_text = getattr(part, "text", None)
            if part_text:
                text_segments.append(part_text)

            fc = getattr(part, "function_call", None)
            if fc is not None:
                fc_name = getattr(fc, "name", None)
                if not isinstance(fc_name, str) or not fc_name.strip():
                    raise LLMResponseError("Gemini returned a function call without a valid name.")
                fc_args = getattr(fc, "args", None)
                if fc_args is None:
                    parsed_args: dict[str, Any] = {}
                elif isinstance(fc_args, Mapping):
                    parsed_args = dict(fc_args)
                else:
                    raise LLMResponseError(
                        f"Gemini returned malformed non-object arguments for '{fc_name}'."
                    )

                provider_id = getattr(fc, "id", None)
                correlation_id = provider_id if provider_id else f"corr_{uuid4().hex[:12]}"
                tool_calls.append(
                    ToolCall(
                        id=correlation_id,
                        name=fc_name,
                        arguments=parsed_args,
                        provider_call_id=provider_id,
                    )
                )

        finish_reason = _map_finish_reason(
            getattr(candidate, "finish_reason", None),
            has_tool_calls=bool(tool_calls),
        )
        combined_text = "\n".join(text_segments) if text_segments else None

        return LLMResponse(
            text=combined_text,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            model=model,
            usage=usage,
            duration_ms=duration_ms,
            retry_count=retry_count,
            provider_response_id=response_id,
            provider_metadata={"provider": "gemini"},
            raw_model_content=content,
        )

    def _estimate_request_tokens(
        self,
        *,
        messages: Sequence[LLMMessage],
        tools: Sequence[ToolDefinition],
        system_instruction: str | None,
    ) -> int:
        tokens = estimate_text_tokens(system_instruction) + estimate_tools_tokens(tools)
        for msg in messages:
            tokens += estimate_text_tokens(msg.text) + 4
        return max(1, tokens)

    def _prune_rate_windows(self, now: float) -> None:
        cutoff = now - 60.0
        while self._request_timestamps and self._request_timestamps[0] <= cutoff:
            self._request_timestamps.popleft()
        while self._token_events and self._token_events[0][0] <= cutoff:
            self._token_events.popleft()

    async def _throttle_if_needed(self, estimated_tokens: int) -> None:
        """Enforce configured RPM and TPM budgets using a 60s sliding window."""
        rpm_limit = self._settings.llm_rpm_limit
        tpm_limit = self._settings.llm_tpm_limit
        if rpm_limit is None and tpm_limit is None:
            return

        now = self._monotonic()
        self._prune_rate_windows(now)

        wait_seconds = 0.0
        if rpm_limit is not None and len(self._request_timestamps) >= rpm_limit:
            oldest_req = self._request_timestamps[0]
            wait_seconds = max(wait_seconds, (oldest_req + 60.0) - now + 0.05)

        if tpm_limit is not None and self._token_events:
            used_tpm = sum(tok for _, tok in self._token_events)
            if used_tpm + estimated_tokens > tpm_limit:
                # Wait until enough token events expire from the 60s window
                acc = used_tpm
                for ts, tok in self._token_events:
                    acc -= tok
                    if acc + estimated_tokens <= tpm_limit:
                        wait_seconds = max(wait_seconds, (ts + 60.0) - now + 0.05)
                        break
                else:
                    wait_seconds = max(wait_seconds, (self._token_events[-1][0] + 60.0) - now + 0.05)

        if wait_seconds > 0:
            await self._sleep(min(wait_seconds, 60.0))
            self._prune_rate_windows(self._monotonic())

    def _record_rate_usage(self, tokens_used: int) -> None:
        now = self._monotonic()
        self._request_timestamps.append(now)
        if tokens_used > 0:
            self._token_events.append((now, tokens_used))

    def _select_candidate_models(self) -> list[str]:
        """Return candidate models skipping any currently in cooldown."""
        primary = self._settings.gemini_model
        all_models = [primary]
        fallback = self._settings.gemini_fallback_model
        if fallback and fallback.strip() and fallback.strip() != primary:
            all_models.append(fallback.strip())

        now = self._monotonic()
        available = [m for m in all_models if self._model_cooldown_until.get(m, 0.0) <= now]
        return available if available else all_models

    def _mark_model_cooldown(self, model_name: str) -> None:
        cooldown = self._settings.llm_model_cooldown_seconds
        if cooldown > 0:
            self._model_cooldown_until[model_name] = self._monotonic() + cooldown

    async def generate(
        self,
        *,
        messages: Sequence[LLMMessage],
        tools: Sequence[ToolDefinition] = (),
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMResponse:
        """Send conversation contents and function declarations to Gemini."""
        client = self._get_sdk_client()
        primary_model = self._settings.gemini_model

        resolved_system = system_instruction
        if resolved_system is None:
            system_msgs = [m.text for m in messages if m.role == MessageRole.SYSTEM and m.text]
            if system_msgs:
                resolved_system = "\n".join(system_msgs)

        contents = self.build_contents(messages)
        config = self.build_config(
            tools=tools,
            system_instruction=resolved_system,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )

        estimated_req_tokens = self._estimate_request_tokens(
            messages=messages,
            tools=tools,
            system_instruction=resolved_system,
        )
        max_retries = self._settings.llm_max_retries
        start_time = time.perf_counter()
        retry_count = 0

        candidate_models = self._select_candidate_models()

        last_error: LLMError | None = None
        for model_idx, active_model in enumerate(candidate_models):
            is_fallback = active_model != primary_model
            model_attempts = 2 if is_fallback else (max_retries + 1)
            for attempt in range(model_attempts):
                try:
                    await self._throttle_if_needed(estimated_req_tokens)
                    raw_response = await client.aio.models.generate_content(
                        model=active_model,
                        contents=contents,
                        config=config,
                    )
                    duration_ms = round((time.perf_counter() - start_time) * 1000.0, 3)
                    normalized = self._normalize_response(
                        raw_response,
                        model=active_model,
                        duration_ms=duration_ms,
                        retry_count=retry_count,
                    )
                    observed_tokens = (
                        normalized.usage.total_tokens
                        if normalized.usage.total_tokens is not None
                        else estimated_req_tokens
                    )
                    self._record_rate_usage(observed_tokens)
                    if is_fallback:
                        meta = dict(normalized.provider_metadata)
                        meta["fallback_used"] = True
                        meta["primary_model"] = primary_model
                        return normalized.model_copy(update={"provider_metadata": meta})
                    return normalized
                except Exception as exc:
                    classified = _classify_sdk_error(exc)
                    last_error = classified
                    self._record_rate_usage(0)
                    can_try_fallback = (
                        model_idx + 1 < len(candidate_models)
                        and (
                            classified.retryable
                            or isinstance(
                                classified,
                                (LLMModelNotFoundError, LLMQuotaExhaustedError),
                            )
                        )
                    )
                    if not classified.retryable:
                        if isinstance(classified, (LLMModelNotFoundError, LLMQuotaExhaustedError)):
                            self._mark_model_cooldown(active_model)
                        if can_try_fallback:
                            retry_count += 1
                            break
                        raise classified from exc
                    if attempt + 1 >= model_attempts:
                        if isinstance(classified, LLMRateLimitError):
                            self._mark_model_cooldown(active_model)
                        if can_try_fallback:
                            retry_count += 1
                            break
                        raise classified from exc
                    retry_count += 1
                    delay = self._compute_backoff(attempt, classified)
                    await self._sleep(delay)

        if last_error is not None:
            raise last_error
        raise LLMTransientError("Exhausted Gemini API retries.")
