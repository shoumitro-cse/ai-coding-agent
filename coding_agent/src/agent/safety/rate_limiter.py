"""safety/rate_limiter.py — `RateLimiter` (plan §8 step 3).

Per-session caps on tool calls, writes, and bytes written.  Raises
:class:`PolicyDenied` when a cap is crossed so callers don't have to
remember to check a return value.
"""
from __future__ import annotations

from agent.safety.types import PolicyDenied, SafetyConfig


class RateLimiter:
    """Cap writes / bytes / total tool calls per session."""

    def __init__(self, cfg: SafetyConfig) -> None:
        self._max_writes = int(cfg.max_writes)
        self._max_bytes  = int(cfg.max_total_bytes)
        self._max_calls  = int(cfg.max_calls)
        self.writes = 0
        self.bytes  = 0
        self.calls  = 0
        self.calls_by_tool: dict[str, int] = {}

    # -- recorders -----------------------------------------------------

    def note_write(self, n_bytes: int) -> None:
        nb = max(0, int(n_bytes))
        if self.writes + 1 > self._max_writes:
            raise PolicyDenied(
                f"write cap exceeded: {self._max_writes}")
        if self.bytes + nb > self._max_bytes:
            raise PolicyDenied(
                f"byte cap exceeded: {self._max_bytes}")
        self.writes += 1
        self.bytes  += nb

    def note_call(self, tool: str) -> None:
        if self.calls + 1 > self._max_calls:
            raise PolicyDenied(
                f"call cap exceeded: {self._max_calls}", tool=tool)
        self.calls += 1
        self.calls_by_tool[tool] = self.calls_by_tool.get(tool, 0) + 1

    # -- introspection -------------------------------------------------

    def snapshot(self) -> dict:
        return {
            "writes": self.writes, "bytes": self.bytes,
            "calls":  self.calls,  "by_tool": dict(self.calls_by_tool),
        }
