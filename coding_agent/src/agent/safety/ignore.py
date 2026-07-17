"""safety/ignore.py — `IgnoreMatcher` (.agentignore + .gitignore-style globs)."""
from __future__ import annotations

import fnmatch
from pathlib import Path


class IgnoreMatcher:
    def __init__(self, patterns: list[str] | None = None) -> None:
        self._patterns = list(patterns or [])

    @classmethod
    def from_file(cls, path: Path) -> "IgnoreMatcher":
        if not path.exists():
            return cls([])
        lines = [
            l.strip() for l in path.read_text().splitlines()
            if l.strip() and not l.lstrip().startswith("#")
        ]
        return cls(lines)

    def matches(self, rel_path: str) -> bool:
        s = rel_path.replace("\\", "/")
        for pat in self._patterns:
            if fnmatch.fnmatch(s, pat) or fnmatch.fnmatch(s, pat.rstrip("/") + "/*"):
                return True
        return False
