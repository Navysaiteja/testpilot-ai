"""LLM client interface, Gemini adapter, schema converter, and fake client."""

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
from testpilot.llm.fake_client import FakeLLMClient, RecordedLLMCall
from testpilot.llm.gemini_client import GeminiLLMClient
from testpilot.llm.gemini_schema import (
    UnsupportedSchemaError,
    to_gemini_function_declaration,
    to_gemini_tool,
)

__all__ = [
    "FakeLLMClient",
    "GeminiLLMClient",
    "LLMAuthenticationError",
    "LLMClient",
    "LLMConfigurationError",
    "LLMError",
    "LLMModelNotFoundError",
    "LLMQuotaExhaustedError",
    "LLMRateLimitError",
    "LLMResponseError",
    "LLMTimeoutError",
    "LLMTransientError",
    "RecordedLLMCall",
    "UnsupportedSchemaError",
    "to_gemini_function_declaration",
    "to_gemini_tool",
]
