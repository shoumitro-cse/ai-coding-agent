"""budget/types.py — plan §10 dataclasses."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class BudgetConfig:
    model_window:   int = 128_000
    output_reserve: int = 4_000
    safety_pad:     int = 1_000
    tokenizer_kind: str = "heuristic"      # "heuristic" | "tiktoken"
    encoding:       str = "cl100k_base"


@dataclass
class PackedContext:
    messages:    list[dict] = field(default_factory=list)
    used_tokens: int = 0
    dropped:     int = 0
