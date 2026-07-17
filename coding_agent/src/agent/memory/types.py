"""memory/types.py — `Turn` + `MemoryConfig` (plan §6).

Tiny shared dataclasses used by every other module in :mod:`agent.memory`.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class Turn:
    """One unit of conversation history.

    ``role`` is one of ``"user" | "assistant" | "tool" | "system"``.
    ``tool`` (optional) is the tool name, only meaningful for ``role="tool"``.
    ``ts``  is a UNIX float timestamp; default = now.
    """
    role:    str
    content: str
    ts:      float       = field(default_factory=time.time)
    tool:    str | None  = None


@dataclass
class MemoryConfig:
    """Knobs for :class:`agent.memory.ConversationMemory` (orchestrator mode)."""
    db_path:        str = ".agent/memory.sqlite"
    short_window:   int = 12         # last N raw turns kept verbatim
    summary_every:  int = 8          # roll up after every N turns
    episodic_top_k: int = 5          # vector hits returned by `recall`
