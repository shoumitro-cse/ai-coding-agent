"""core/rag/mmr.py — :class:`MmrDiversifier` (plan §2.5).

MMR = Maximal Marginal Relevance (Carbonell & Goldstein, 1998).
"""
from __future__ import annotations

from typing import Any

from .types import Hit

try:
    import numpy as np                                 # type: ignore
    _HAS_NP = True
except Exception:                                       # noqa: BLE001
    np = None                                           # type: ignore[assignment]
    _HAS_NP = False


class MmrDiversifier:
    """Vector-aware when an embedder is available, else path-MMR.

    Flow (called from pipeline stage 7)::

        run(query, hits, k)
          │
          ├─ embedder available + numpy?
          │   yes → vector MMR:
          │     Greedy pick that maximises:
          │       λ × sim(hit, query) − (1−λ) × max_sim(hit, already_picked)
          │     λ=0.5 balances relevance vs novelty; each pick is the most
          │     relevant chunk that is least similar to what's already selected.
          │
          └─ no embedder / no numpy?
              fallback → path MMR:
                No two adjacent picks from the same file; preserves rank
                order otherwise. First 2 picks per file tie with other files;
                beyond 2, the file is deprioritised.

    Example: 5 hits from models.py and 3 from views.py — without MMR all
    5 model chunks might dominate. With MMR, the result interleaves both
    files so the LLM sees diverse context.

    Graceful: no embedder → path_mmr; no numpy → path_mmr.
    """

    def __init__(self, lam: float = 0.5, embedder: Any = None) -> None:
        self.lam = lam
        self._emb = embedder

    # ---------- public ----------

    def run(self, query: str, hits: list[Hit], *, k: int) -> list[Hit]:
        if not hits or k <= 0:
            return []
        if self._emb is None or not _HAS_NP:
            return self.path_mmr(hits, k=k)
        try:
            qvec = self._emb.embed([query])[0]
            cvecs = self._emb.embed([h.text or h.path or h.id for h in hits])
        except Exception:                              # noqa: BLE001
            return self.path_mmr(hits, k=k)
        return self._vector_mmr(qvec, hits, cvecs, k=k, lam=self.lam)

    # ---------- path-level fallback ----------

    @staticmethod
    def path_mmr(candidates: list[Hit], *, k: int) -> list[Hit]:
        """Return the top-k with no two adjacent picks from the same file.

        O(n·k) but deterministic; preserves the input ranking order
        otherwise.
        """
        if not candidates or k <= 0:
            return []
        out: list[Hit] = []
        used: dict[str, int] = {}
        pool = list(candidates)
        while pool and len(out) < k:
            # Bucket the per-path use count by 2: the first two picks from
            # a path tie with first picks from other paths, so a strong
            # second chunk from one file outranks a weak first chunk from
            # another. Beyond two, the path is genuinely deprioritised.
            best = min(
                range(len(pool)),
                key=lambda i: (used.get(pool[i].path, 0) // 2, pool[i].rank),
            )
            h = pool.pop(best)
            out.append(h)
            used[h.path] = used.get(h.path, 0) + 1
        return out

    # ---------- vector-aware ----------

    @classmethod
    def _vector_mmr(
        cls,
        query_vec: list[float],
        candidates: list[Hit],
        vecs: list[list[float]],
        *,
        k: int,
        lam: float,
    ) -> list[Hit]:
        if not _HAS_NP:
            return cls.path_mmr(candidates, k=k)
        qv = np.asarray(query_vec, dtype=np.float32)
        cm = np.asarray(vecs, dtype=np.float32)
        # cosine == dot product when both sides are L2-normalised; we
        # don't assume normalisation here so divide by ||·||.
        qn = np.linalg.norm(qv) or 1.0
        cn = np.linalg.norm(cm, axis=1)
        cn[cn == 0] = 1.0
        qsim = (cm @ qv) / (cn * qn)
        selected: list[int] = []
        n = len(candidates)
        while len(selected) < min(k, n):
            if not selected:
                i = int(qsim.argmax())
            else:
                sub = cm[selected]
                sn = np.linalg.norm(sub, axis=1)
                sn[sn == 0] = 1.0
                div = (cm @ sub.T) / (cn[:, None] * sn[None, :])
                div = div.max(axis=1)
                score = lam * qsim - (1.0 - lam) * div
                for j in selected:
                    score[j] = -1e9
                i = int(score.argmax())
            selected.append(i)
        return [candidates[i] for i in selected]
