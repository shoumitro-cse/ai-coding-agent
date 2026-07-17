"""core/rag/fuse.py — :class:`RrfFuser` (plan §2.2 + §2.8).

Reciprocal Rank Fusion + multiplicative score boosts, packaged as a
single class so callers never reach for free helpers.

How it works::

    # 1. The pipeline runs two retrievers in parallel:
    #      dense  = vector_store.query("Product model")  → [views.py, models.py, ...]
    #      sparse = bm25.query("Product model")          → [models.py, serializers.py, ...]
    #
    # 2. RrfFuser.run([dense, sparse]) merges them by Reciprocal Rank Fusion:
    #      score(hit) = Σ  1 / (k + rank_in_list + 1)   for each list containing hit
    #    A hit ranked #1 in both lists scores highest; a hit in only one list
    #    still appears but ranked lower. No per-corpus α-tuning needed.
    #
    # 3. (Optional) apply_boosts() multiplies RRF scores by context signals:
    #      × 1.5  if the file is currently open in the editor
    #      × 1.3  if the query symbol exactly matches the hit symbol
    #      × 0.8–1.0  recency decay (fresher edits score higher)
    #    Boosts compose multiplicatively — a fresh, open, exact-match file
    #    gets all three.

"""
from __future__ import annotations

import time
from typing import Iterable

from .types import Hit


class RrfFuser:
    """Merge ranked lists by RRF and (optionally) apply post-rerank boosts."""

    def __init__(self, k: int = 60) -> None:
        self.k = k

    # ---------- RRF (§2.2) ----------

    def run(self, ranked_lists: list[list[Hit]]) -> list[Hit]:
        """Merge N ranked lists by Reciprocal Rank Fusion (Cormack 2009).

        Scale-invariant — the only fusion algorithm that doesn't need
        per-corpus α-tuning. We carry the *first-seen* :class:`Hit`
        instance per id, so its richer metadata (text/span/source)
        survives the merge.
        """
        scores: dict[str, float] = {}
        keep:   dict[str, Hit]   = {}
        for lst in ranked_lists:
            items = list(lst)
            for rank, hit in enumerate(items):
                kid = hit.id or f"{hit.source}::{hit.path}::{hit.start_line}"
                scores[kid] = scores.get(kid, 0.0) + 1.0 / (self.k + rank + 1)
                if kid not in keep:
                    keep[kid] = hit
                else:
                    # Prefer the variant that has actual text — BM25 hits
                    # without a metadata join can be id-only.
                    if not keep[kid].text and hit.text:
                        keep[kid] = hit
        out = list(keep.values())
        for h in out:
            kid = h.id or f"{h.source}::{h.path}::{h.start_line}"
            h.rrf_score = scores[kid]
            h.score = scores[kid]
        out.sort(key=lambda h: -h.rrf_score)
        for i, h in enumerate(out):
            h.rank = i
        return out

    # ---------- post-rerank boosts (§2.8) ----------

    @staticmethod
    def apply_boosts(
        hits: list[Hit],
        *,
        active_files: Iterable[str] = (),
        half_life_days: float = 14.0,
        active_file_boost: float = 1.5,
        symbol_exact_boost: float = 1.3,
        now_ns: int | None = None,
    ) -> list[Hit]:
        """Re-score in place, then sort by ``final_score`` descending.

        Multiplicative boosts so they compose: a freshly-edited file
        you have open that exact-matched a symbol gets all three.
        """
        active = set(active_files)
        now = now_ns or time.time_ns()
        half = max(1.0, half_life_days * 86_400 * 1e9)
        for h in hits:
            boost = 1.0
            if h.path and h.path in active:
                boost *= active_file_boost
            if h.symbol_exact:
                boost *= symbol_exact_boost
            if h.mtime_ns:
                age = max(0, now - h.mtime_ns)
                # Smoothly: 0.8 baseline + up-to-0.2 freshness; never punishes.
                boost *= 0.5 ** (age / half) * 0.2 + 0.8
            # Use rerank_score when available, otherwise the RRF score.
            base = h.rerank_score if h.rerank_score else h.rrf_score
            if not base:
                base = h.score
            h.final_score = base * boost
        hits.sort(key=lambda h: -h.final_score)
        return hits
