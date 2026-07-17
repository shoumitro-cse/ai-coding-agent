"""budget/compactor.py — `Compactor` (plan §10 step 3).

Replace a run of evicted middle turns with one rolling summary.  Uses
the §6 :class:`Summariser` when one is provided; otherwise emits a
deterministic placeholder so the loop still works in tests.
"""
from __future__ import annotations

from typing import Any

from agent.memory.types import Turn


class Compactor:
    """Roll a list of dropped messages into a single system summary dict."""

    def __init__(self, summariser: Any | None = None) -> None:
        self.s = summariser

    def compact(self, dropped: list[dict]) -> dict | None:
        if not dropped:
            return None
        if self.s is None:
            preview = self._preview(dropped)
            content = (f"[summary of {len(dropped)} earlier turns]\n"
                       f"{preview}")
            return {"role": "system", "content": content}
        try:
            turns = [Turn(role=str(m.get("role", "user")),
                          content=str(m.get("content") or ""))
                     for m in dropped]
            text = self.s.summarise(turns)
        except Exception as e:                               # pragma: no cover
            text = f"[summary failed: {e}]"
        return {"role": "system",
                "content": f"[summary of {len(dropped)} earlier turns]\n{text}"}

    @staticmethod
    def _preview(dropped: list[dict], cap: int = 400) -> str:
        bits: list[str] = []
        for m in dropped:
            r = (m or {}).get("role", "?")
            c = " ".join(str((m or {}).get("content", "")).split())
            bits.append(f"{r}: {c[:80]}")
        out = " | ".join(bits)
        return out[:cap] + ("…" if len(out) > cap else "")
