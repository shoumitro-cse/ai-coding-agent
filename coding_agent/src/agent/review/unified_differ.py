"""review/unified_differ.py — `UnifiedDiffer` (plan §7 step 2).

Pure-stdlib diff so the agent can review in-memory before/after pairs
without ever touching disk or the git CLI.
"""
from __future__ import annotations

import difflib
import re

from agent.review.types import DiffHunk

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_NUL = "\x00"


class UnifiedDiffer:
    """Compute unified-diff hunks between two text snapshots."""

    def __init__(self, context: int = 3) -> None:
        self._n = int(context)

    def diff(self, before: str | None, after: str | None,
             path: str = "<text>") -> list[DiffHunk]:
        # Binary detection — emit a single sentinel hunk.
        if self._looks_binary(before) or self._looks_binary(after):
            return [DiffHunk(path=path, a_start=0, a_count=0,
                             b_start=0, b_count=0, lines=[],
                             is_binary=True)]

        a = (before or "").splitlines()
        b = (after or "").splitlines()
        raw = list(difflib.unified_diff(
            a, b, fromfile=path, tofile=path, n=self._n, lineterm=""))
        return self._parse(raw, path)

    # -- internal ------------------------------------------------------

    @staticmethod
    def _looks_binary(text: str | None) -> bool:
        return bool(text) and (_NUL in text)

    @staticmethod
    def _parse(raw: list[str], path: str) -> list[DiffHunk]:
        hunks: list[DiffHunk] = []
        cur: DiffHunk | None = None
        for line in raw:
            if line.startswith("---") or line.startswith("+++"):
                continue
            m = _HUNK_RE.match(line)
            if m:
                if cur is not None:
                    hunks.append(cur)
                a_s = int(m.group(1)); a_c = int(m.group(2) or "1")
                b_s = int(m.group(3)); b_c = int(m.group(4) or "1")
                cur = DiffHunk(path=path, a_start=a_s, a_count=a_c,
                               b_start=b_s, b_count=b_c, lines=[])
                continue
            if cur is not None:
                cur.lines.append(line)
        if cur is not None:
            hunks.append(cur)
        return hunks
