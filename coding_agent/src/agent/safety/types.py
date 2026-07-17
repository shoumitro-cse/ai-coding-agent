"""safety/types.py — plan §8 dataclasses + exception."""
from __future__ import annotations

from dataclasses import dataclass, field


class PolicyDenied(Exception):
    """Raised by PathPolicy / CommandPolicy / RateLimiter when a check fails."""

    def __init__(self, reason: str, *, tool: str = "", subject: str = "") -> None:
        super().__init__(reason)
        self.reason = reason
        self.tool = tool
        self.subject = subject


@dataclass
class SafetyConfig:
    repo_root:       str
    blocked_argvs:   list[list[str]] = field(default_factory=list)
    max_command_sec: int = 30
    max_writes:      int = 50
    max_total_bytes: int = 5_000_000
    max_calls:       int = 1_000
    audit_path:      str = ".agent/audit.jsonl"
