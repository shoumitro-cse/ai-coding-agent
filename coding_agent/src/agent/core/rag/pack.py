"""core/rag/pack.py — :class:`ContextPacker` (plan §2.10).

Greedy token-budgeted assembly: walk hits in score order and emit
``# path:start-end (score=…)`` headers + fenced code blocks while the
running estimate stays under the budget.

The token estimator is the free 4-chars-per-token heuristic
:meth:`ContextPacker.ntoks`. Swap to ``tiktoken`` only when the agent
is billed per token — see plan §10.

Two text-shaping helpers also live here as static methods because
they're applied right before packing:

* :meth:`ContextPacker.expand`   — ±N line parent-context expand (§2.9)
* :meth:`ContextPacker.highlight` — citation marker prefix (§2.9.2)
"""
from __future__ import annotations

import re
from pathlib import Path

from .types import Hit


class ContextPacker:
    """Pack ranked :class:`Hit` blocks into a token budget."""

    def __init__(self, budget_tokens: int = 6_000) -> None:
        self.budget = max(1, budget_tokens)

    def run(self, hits: list[Hit]) -> tuple[list[Hit], str]:
        kept: list[Hit] = []
        parts: list[str] = []
        used = 0
        for h in hits:
            block = self._format(h)
            cost = self.ntoks(block)
            if used + cost > self.budget:
                # Don't *break* — a smaller later chunk might still fit.
                continue
            kept.append(h)
            parts.append(block)
            used += cost
        return kept, "\n".join(parts)

    # ---------- token estimator (§2.10) ----------

    @staticmethod
    def ntoks(s: str) -> int:
        """4-chars-per-token heuristic; deliberately a slight over-estimate."""
        return max(1, len(s) // 4)

    # ---------- ±N line expansion (§2.9) ----------

    @staticmethod
    def expand(hit: Hit, *, repo_root: Path | str = ".",
               pad: int = 8, max_lines: int = 200) -> Hit:
        """Return a copy of ``hit`` with ``text`` expanded ±``pad`` lines.

        Reads ``repo_root / hit.path`` if needed; silently no-ops on
        OSError. ``max_lines`` caps the resulting block so we don't
        blow up on giant files.
        """
        if not hit.path:
            return hit
        path = Path(repo_root) / hit.path
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return hit
        s = max(0, hit.start_line - 1 - pad)
        e = min(len(lines), hit.end_line + pad)
        if e - s > max_lines:
            e = s + max_lines
        if s >= e:
            # File shrank since indexing (or empty file): the original
            # span no longer points at any text. Return the hit
            # untouched rather than handing back an empty slice.
            return hit
        new = Hit(**hit.__dict__)
        new.text = "\n".join(lines[s:e])
        new.span = (s + 1, e)
        return new

    # ---------- citation highlighting (§2.9.2) ----------

    @staticmethod
    def highlight(hit: Hit, query: str) -> Hit:
        """Prefix matched lines with ``►`` so the LLM follows them reliably."""
        terms = {t.lower() for t in re.findall(r"\w{3,}", query)}
        if not terms:
            return hit
        out: list[str] = []
        for ln in hit.text.splitlines():
            low = ln.lower()
            out.append(("►  " + ln) if any(t in low for t in terms) else ("   " + ln))
        new = Hit(**hit.__dict__)
        new.text = "\n".join(out)
        new.highlight = "►"
        return new

    # ---------- helpers ----------

    @staticmethod
    def _format(h: Hit) -> str:
        score = h.final_score or h.rerank_score or h.rrf_score or h.score
        a, b = h.span if h.span else (0, 0)
        return (
            f"# {h.path}:{a}-{b}  (score={score:.3f})\n"
            f"```{h.lang}\n{h.text}\n```"
        )
