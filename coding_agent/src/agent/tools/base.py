"""tools/base.py — `Tool` ABC. See [plan §09](../../../plan/09-tool-calling.md)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolResult:
    ok: bool
    data: Any = None
    error: str | None = None
    meta: dict = field(default_factory=dict)


class Tool(ABC):
    """One tool the agent loop can call. Subclasses set `name` and `schema`
    as class attributes; `run` performs the work and returns a `ToolResult`.
    """

    name: str = ""
    schema: dict = {}

    @abstractmethod
    def run(self, **kwargs: Any) -> ToolResult: ...
