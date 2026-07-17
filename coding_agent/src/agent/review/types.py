"""review/types.py — diff dataclasses (plan §7)."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DiffHunk:
    path:      str
    a_start:   int
    a_count:   int
    b_start:   int
    b_count:   int
    lines:     list[str] = field(default_factory=list)   # +/- prefixed
    is_binary: bool = False


@dataclass
class DiffSummary:
    files_changed: int
    insertions:    int
    deletions:     int
    touched:       list[str] = field(default_factory=list)
