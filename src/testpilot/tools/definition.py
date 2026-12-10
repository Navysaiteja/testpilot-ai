"""Tool definition abstraction associating metadata, schema, and callable."""

from dataclasses import dataclass
from enum import Enum
import inspect
from typing import Any, Callable

from pydantic import BaseModel, ConfigDict


class ToolSideEffect(str, Enum):
    """Side-effect classification used by execution policies and retry logic."""

    READ_ONLY = "read_only"
    STATE_CHANGING = "state_changing"


class ToolInputSchema(BaseModel):
    """Base Pydantic schema for tool inputs that forbids unexpected arguments."""

    model_config = ConfigDict(extra="forbid")


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    """Immutable definition binding an LLM-facing tool schema to a Python callable.

    Supports both synchronous and asynchronous callables:
    - Async callables (`async def`) are awaited with `asyncio.wait_for`.
    - Sync callables (`def`) are offloaded via `asyncio.to_thread` and bounded
      with `asyncio.wait_for` (note: a timed-out worker thread cannot be forcibly
      terminated by Python and may finish in the background).
    """

    name: str
    description: str
    input_schema: type[BaseModel]
    func: Callable[..., Any]
    timeout_seconds: float = 10.0
    side_effect: ToolSideEffect = ToolSideEffect.READ_ONLY
    requires_approval: bool = False

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("Tool name must be a non-empty string.")
        if not self.description or not self.description.strip():
            raise ValueError("Tool description must be a non-empty string.")
        if not (isinstance(self.input_schema, type) and issubclass(self.input_schema, BaseModel)):
            raise TypeError("input_schema must be a Pydantic BaseModel subclass.")
        if not callable(self.func):
            raise TypeError("func must be callable.")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than zero.")

    @property
    def is_async(self) -> bool:
        """Return True if the underlying callable is a coroutine function."""
        return inspect.iscoroutinefunction(self.func)
