"""patch/conflict.py — `ConflictMarkerScanner` (plan §4 step 3 sidebar)."""
from __future__ import annotations

import re
from pathlib import Path

CONFLICT_RE = re.compile(rb"^<{7} |^={7}$|^>{7} ", re.M)


class ConflictMarkerScanner:
    """Returns the list of files containing leftover merge-conflict markers."""

    def scan(self, repo: Path, paths: list[str]) -> list[str]:
        bad: list[str] = []
        for rel in paths:
            p = repo / rel
            try:
                if p.is_file() and CONFLICT_RE.search(p.read_bytes()):
                    bad.append(rel)
            except OSError:
                continue
        return bad
