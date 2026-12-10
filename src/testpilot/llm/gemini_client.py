"""Google Gemini LLM client using the official `google-genai` SDK."""

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
import random
import time
from typing import Any
from uuid import uuid4

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from testpilot.config import Settings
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
            if "quota" in lowered and "per minute" not in lowered and "rate limit" not in lowered:
                return LLMQuotaExhaustedError(
                    "Gemini API quota exhausted.",
                    status_code=429,
                )
            return LLMRateLimitError(
                "Gemini API rate limit exceeded.",
                status_code=429,
                retry_after_seconds=_extract_retry_after(exc),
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
    ) -> None:
        self._settings = settings
        self._sdk_client = sdk_client
        self._sleep = sleep_func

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
        model = self._settings.gemini_model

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

        max_retries = self._settings.llm_max_retries
        start_time = time.perf_counter()
        retry_count = 0

        candidate_models = [model]
        fallback = self._settings.gemini_fallback_model
        if fallback and fallback.strip() and fallback.strip() != model:
            candidate_models.append(fallback.strip())

        last_error: LLMError | None = None
        for model_idx, active_model in enumerate(candidate_models):
            is_fallback = model_idx > 0
            model_attempts = 2 if is_fallback else (max_retries + 1)
            for attempt in range(model_attempts):
                try:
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
                    if is_fallback:
                        meta = dict(normalized.provider_metadata)
                        meta["fallback_used"] = True
                        meta["primary_model"] = model
                        return normalized.model_copy(update={"provider_metadata": meta})
                    return normalized
                except Exception as exc:
                    classified = _classify_sdk_error(exc)
                    last_error = classified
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
                        if can_try_fallback:
                            retry_count += 1
                            break
                        raise classified from exc
                    if attempt + 1 >= model_attempts:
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
