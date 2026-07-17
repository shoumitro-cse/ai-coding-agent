"""review/diff_renderer.py — `DiffRenderer` (plan §7 step 3).

ANSI / plain-text renderer.  Caps very long files, collapses binary
diffs, and produces a per-run :class:`DiffSummary`.
"""
from __future__ import annotations

from agent.review.types import DiffHunk, DiffSummary

_GREEN = "\033[32m"
_RED   = "\033[31m"
_CYAN  = "\033[36m"
_BOLD  = "\033[1m"
_RESET = "\033[0m"


class DiffRenderer:
    """Render a list of :class:`DiffHunk` to a human-readable string."""

    def __init__(self, color: bool = True,
                 max_lines_per_file: int = 200) -> None:
        self.color = bool(color)
        self.cap = int(max_lines_per_file)

    # -- public --------------------------------------------------------

    def render(self, hunks: list[DiffHunk]) -> str:
        if not hunks:
            return ""
        out: list[str] = []
        # Group by file path so we can apply per-file cap.
        by_path: dict[str, list[DiffHunk]] = {}
        for h in hunks:
            by_path.setdefault(h.path, []).append(h)

        for path, group in by_path.items():
            out.append(self._paint(f"--- a/{path}", _BOLD))
            out.append(self._paint(f"+++ b/{path}", _BOLD))
            if any(h.is_binary for h in group):
                out.append(f"<binary file: {path}>")
                continue
            lines = self._collect(group)
            if len(lines) > self.cap:
                kept = lines[: self.cap]
                kept.append(self._paint(
                    f"… {len(lines) - self.cap} more lines truncated", _CYAN))
                lines = kept
            out.extend(lines)
        return "\n".join(out)

    def render_text(self, diff_text: str) -> str:
        """Colourise a raw unified-diff string (used by `git diff`)."""
        if not self.color:
            return diff_text
        out: list[str] = []
        for line in diff_text.splitlines():
            out.append(self._paint_line(line))
        return "\n".join(out)

    def summarise(self, hunks: list[DiffHunk]) -> DiffSummary:
        ins = dele = 0
        touched: list[str] = []
        for h in hunks:
            if h.path not in touched:
                touched.append(h.path)
            if h.is_binary:
                continue
            for ln in h.lines:
                if ln.startswith("+") and not ln.startswith("+++"):
                    ins += 1
                elif ln.startswith("-") and not ln.startswith("---"):
                    dele += 1
        return DiffSummary(files_changed=len(touched),
                           insertions=ins, deletions=dele,
                           touched=touched)

    # -- internal ------------------------------------------------------

    def _collect(self, group: list[DiffHunk]) -> list[str]:
        out: list[str] = []
        for h in group:
            out.append(self._paint(
                f"@@ -{h.a_start},{h.a_count} +{h.b_start},{h.b_count} @@",
                _CYAN))
            for line in h.lines:
                out.append(self._paint_line(line))
        return out

    def _paint_line(self, line: str) -> str:
        if not self.color:
            return line
        if line.startswith("+") and not line.startswith("+++"):
            return f"{_GREEN}{line}{_RESET}"
        if line.startswith("-") and not line.startswith("---"):
            return f"{_RED}{line}{_RESET}"
        if line.startswith("@@"):
            return f"{_CYAN}{line}{_RESET}"
        return line

    def _paint(self, text: str, code: str) -> str:
        return f"{code}{text}{_RESET}" if self.color else text
