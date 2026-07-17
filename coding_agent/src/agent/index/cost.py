"""index/cost.py — `CostGate` (plan §1.5.4).

The default `LocalEmbedder` is free, so this gate short-circuits to
$0 and never fires. It only matters once a user opts into a paid
provider — at which point we refuse to silently bill them $50 for
pointing the agent at a monorepo by mistake.

Per the OOP rule (no free helpers in the public namespace), every
former module-level function (``estimate_embed_cost``, ``cost_gate``,
``_ntoks``) is now a ``@staticmethod`` on :class:`CostGate`.
"""
from __future__ import annotations

from typing import Iterable


class CostGateError(RuntimeError):
    """Raised when projected spend exceeds the configured cap."""


class CostGate:
    """USD-per-1M-token estimator + assertion gate for paid embedders."""

    # USD per 1M tokens. Models absent from this map are treated as free.
    EMBED_PRICE_PER_1M: dict[str, float] = {
        "text-embedding-3-small":   0.02,
        "text-embedding-3-large":   0.13,
        "voyage-code-3":            0.18,
        "embed-english-v3.0":       0.10,
        "embed-multilingual-v3.0":  0.10,
    }

    @staticmethod
    def _ntoks(text: str) -> int:
        """~1 word == 1.3 tokens — same heuristic as ``ChunkEnricher.truncate_to_tokens``."""
        return max(1, int(len(text.split()) * 1.3))

    @classmethod
    def estimate(cls, records: Iterable[dict | object], model: str) -> float:
        """Sum projected USD spend across ``records``. Reads ``content``
        from dicts or attribute-style objects (``ChunkRecord``)."""
        if model not in cls.EMBED_PRICE_PER_1M:
            return 0.0
        total = 0
        for r in records:
            text = r.get("content", "") if isinstance(r, dict) else getattr(r, "content", "")
            total += cls._ntoks(text)
        return total / 1_000_000 * cls.EMBED_PRICE_PER_1M[model]

    @classmethod
    def check(cls, records: Iterable, model: str, max_usd: float) -> float:
        """Raise :class:`CostGateError` if the projected spend exceeds
        ``max_usd``. Returns the projected dollar amount on success."""
        cost = cls.estimate(records, model)
        if cost > max_usd:
            raise CostGateError(
                f"refusing to embed: estimated ${cost:.2f} > cap ${max_usd:.2f} "
                f"(model={model!r})"
            )
        return cost


__all__ = ["CostGate", "CostGateError"]
