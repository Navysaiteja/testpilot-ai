"""Deterministic fake LLM client for offline testing and demonstrations."""

from dataclasses import dataclass
from typing import Sequence

from testpilot.llm.client import LLMClient
from testpilot.models import LLMMessage, LLMResponse
from testpilot.tools.definition import ToolDefinition


@dataclass(frozen=True, slots=True)
class RecordedLLMCall:
    """Snapshot of a single request received by `FakeLLMClient`."""

    messages: list[LLMMessage]
    tools: list[ToolDefinition]
    system_instruction: str | None
    temperature: float | None
    max_output_tokens: int | None


class FakeLLMClient(LLMClient):
    """Scripted `LLMClient` that returns deterministic responses without API calls."""

    def __init__(self, scripted_items: Sequence[LLMResponse | Exception]) -> None:
        self._scripted: list[LLMResponse | Exception] = list(scripted_items)
        self.received_calls: list[RecordedLLMCall] = []

    async def generate(
        self,
        *,
        messages: Sequence[LLMMessage],
        tools: Sequence[ToolDefinition] = (),
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMResponse:
        """Record the call and return (or raise) the next scripted item."""
        self.received_calls.append(
            RecordedLLMCall(
                messages=list(messages),
                tools=list(tools),
                system_instruction=system_instruction,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            )
        )
        if not self._scripted:
            raise RuntimeError("FakeLLMClient has no remaining scripted responses.")

        item = self._scripted.pop(0)
        if isinstance(item, Exception):
            raise item

        metadata = dict(item.provider_metadata)
        metadata.setdefault("simulated", True)
        return item.model_copy(update={"provider_metadata": metadata})
