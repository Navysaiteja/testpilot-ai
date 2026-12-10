"""Provider-independent abstract LLM client interface."""

from abc import ABC, abstractmethod
from typing import Sequence

from testpilot.models import LLMMessage, LLMResponse
from testpilot.tools.definition import ToolDefinition


class LLMClient(ABC):
    """Abstract interface for communicating with an LLM provider.

    Implementations convert internal `LLMMessage` and `ToolDefinition` objects
    into provider requests, return normalized `LLMResponse` objects, and never
    execute tools or manage the autonomous agent loop.
    """

    @abstractmethod
    async def generate(
        self,
        *,
        messages: Sequence[LLMMessage],
        tools: Sequence[ToolDefinition] = (),
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMResponse:
        """Send conversation messages and tool schemas to the model provider."""
