"""index/bm25_rank.py — `RankBM25Index` (rank-bm25 stdlib-ish fallback)."""
from __future__ import annotations

from agent.index.bm25 import BM25Index


class RankBM25Index(BM25Index):
    def __init__(self) -> None:
        self._ids: list[str] = []
        self._bm25 = None

    def _tok(self, s: str) -> list[str]:
        return [t for t in s.lower().split() if t]

    def index(self, docs):
        try:
            from rank_bm25 import BM25Okapi
        except ImportError as e:
            raise RuntimeError("install with `pip install -e .[rag]`") from e
        self._ids = [d[0] for d in docs]
        self._bm25 = BM25Okapi([self._tok(d[1]) for d in docs])

    def search(self, query, k=20):
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(self._tok(query))
        ranked = sorted(zip(self._ids, scores), key=lambda x: x[1], reverse=True)
        return ranked[:k]
