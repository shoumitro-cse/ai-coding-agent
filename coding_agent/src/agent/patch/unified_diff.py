"""patch/unified_diff.py — `UnifiedDiff` parser. See [plan §04](../../../plan/04-patch-editing.md)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class FilePatch:
    old_path: str
    new_path: str
    body:     str    # full hunk-text incl. headers


class UnifiedDiff:
    """Splits a unified-diff blob into per-file patches. We don't apply
    here; `PatchApplier` shells out to `patch` or rewrites files."""

    def __init__(self, text: str) -> None:
        self._text = text

    def files(self) -> list[FilePatch]:
        out: list[FilePatch] = []
        cur: list[str] = []
        old = new = ""
        for line in self._text.splitlines(keepends=True):
            if line.startswith("--- "):
                if cur:
                    out.append(FilePatch(old, new, "".join(cur))); cur = []
                old = line[4:].strip().lstrip("ab/").strip()
            elif line.startswith("+++ "):
                new = line[4:].strip().lstrip("ab/").strip()
                cur.append(line)
            else:
                cur.append(line)
        if cur:
            out.append(FilePatch(old, new, "".join(cur)))
        return out
