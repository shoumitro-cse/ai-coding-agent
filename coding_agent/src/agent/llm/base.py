"""llm/base.py — `LLMClient` ABC + dataclasses. See [plan §17](../../../plan/17-model-routing.md)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Iterator


@dataclass
class Message:
    role:    str               # "system" | "user" | "assistant" | "tool"
    content: str
    name:    str | None = None
    tool_call_id: str | None = None
    tool_calls:   list["ToolCall"] = field(default_factory=list)


@dataclass
class ToolCall:
    id:        str
    name:      str
    arguments: dict


@dataclass
class LLMResponse:
    content:    str
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage:      dict = field(default_factory=dict)
    model:      str = ""


class LLMClient(ABC):
    """Tiny LLM contract. Decorators (Streaming/Cache/Redacting/Tracing/Resilient/Router)
    all wrap one of these."""

    @abstractmethod
    def chat(self, messages: list[Message], *, tools: list[dict] | None = None,
             temperature: float = 0.2, max_tokens: int = 1024) -> LLMResponse: ...

    def stream(self, messages: list[Message], **kwargs) -> Iterator[str]:
        """Default: synthesize a single chunk from `chat`. Concretes can override."""
        yield self.chat(messages, **kwargs).content
