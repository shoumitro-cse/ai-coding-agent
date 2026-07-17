"""telemetry/cost.py — `CostCalculator`. Skeleton."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Price:
    in_per_1k:  float
    out_per_1k: float


class CostCalculator:
    def __init__(self, table: dict[str, Price] | None = None) -> None:
        self._table = table or {}

    def cost(self, model: str, in_tokens: int, out_tokens: int) -> float:
        p = self._table.get(model)
        if p is None:
            return 0.0
        return (in_tokens / 1000) * p.in_per_1k + (out_tokens / 1000) * p.out_per_1k
