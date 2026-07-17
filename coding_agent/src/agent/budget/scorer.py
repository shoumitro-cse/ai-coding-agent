"""budget/scorer.py — `MessageScorer` (plan §10 step 2).

Per-message keep priority used by :class:`ContextBudget` when it has to
drop turns to fit under the window.  Higher score = keep first.

Order (high → low):
    1. ``system``       — never evict if at all possible
    2. ``tool``         — recent tool results disambiguate the assistant turn
    3. ``user``         — preserve the user's intent
    4. ``assistant``    — older assistant turns are the cheapest to summarise
    5. anything else
A small recency boost is added so the newest turns win ties.
"""
from __future__ import annotations

from typing import Mapping

_BASE: Mapping[str, float] = {
    "system":    100.0,
    "tool":       80.0,
    "user":       60.0,
    "assistant":  40.0,
}


class MessageScorer:
    """Per-message keep score: system > tools > recent > older > stale."""

    def __init__(self, recency_weight: float = 10.0) -> None:
        self._w = float(recency_weight)

    def score(self, msg: dict, idx: int, total: int) -> float:
        if total <= 1:
            recency = 1.0
        else:
            recency = idx / float(total - 1)
        role = (msg or {}).get("role", "")
        return _BASE.get(role, 20.0) + self._w * recency
