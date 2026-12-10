"""Provider-independent LLM error hierarchy for reliability and retry control."""


class LLMError(Exception):
    """Base exception for all LLM client failures."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        status_code: int | None = None,
        error_code: str = "LLM_ERROR",
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code
        self.error_code = error_code


class LLMConfigurationError(LLMError):
    """Missing or invalid LLM configuration (never retried)."""

    def __init__(self, message: str) -> None:
        super().__init__(message, retryable=False, error_code="LLM_CONFIGURATION_ERROR")


class LLMAuthenticationError(LLMError):
    """Invalid credentials or insufficient permissions (never retried)."""

    def __init__(self, message: str, *, status_code: int | None = 401) -> None:
        super().__init__(
            message,
            retryable=False,
            status_code=status_code,
            error_code="LLM_AUTHENTICATION_ERROR",
        )


class LLMModelNotFoundError(LLMError):
    """Requested model identifier is invalid or unavailable (never retried)."""

    def __init__(self, message: str, *, status_code: int | None = 404) -> None:
        super().__init__(
            message,
            retryable=False,
            status_code=status_code,
            error_code="LLM_MODEL_NOT_FOUND",
        )


class LLMRateLimitError(LLMError):
    """Temporary rate limit from provider (retryable with backoff)."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = 429,
        retry_after_seconds: float | None = None,
        quota_dimension: str | None = None,
        provider_detail: str | None = None,
    ) -> None:
        super().__init__(
            message,
            retryable=True,
            status_code=status_code,
            error_code="LLM_RATE_LIMIT",
        )
        self.retry_after_seconds = retry_after_seconds
        self.quota_dimension = quota_dimension
        self.provider_detail = provider_detail


class LLMQuotaExhaustedError(LLMError):
    """Account or project quota exhausted (not resolved by immediate retries)."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = 429,
        quota_dimension: str | None = None,
        provider_detail: str | None = None,
    ) -> None:
        super().__init__(
            message,
            retryable=False,
            status_code=status_code,
            error_code="LLM_QUOTA_EXHAUSTED",
        )
        self.quota_dimension = quota_dimension
        self.provider_detail = provider_detail


class LLMTimeoutError(LLMError):
    """LLM request exceeded the configured timeout (retryable)."""

    def __init__(self, message: str) -> None:
        super().__init__(message, retryable=True, error_code="LLM_TIMEOUT")


class LLMTransientError(LLMError):
    """Transient network or 5xx server failure (retryable)."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(
            message,
            retryable=True,
            status_code=status_code,
            error_code="LLM_TRANSIENT_ERROR",
        )


class LLMResponseError(LLMError):
    """Malformed, safety-blocked, or unusable provider response (not retried)."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "LLM_RESPONSE_ERROR",
    ) -> None:
        super().__init__(message, retryable=False, error_code=error_code)
