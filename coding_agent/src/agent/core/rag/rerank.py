"""core/rag/rerank.py — :class:`CrossEncoderReranker` (plan §2.4).

The reranker is the single biggest quality lever in the whole stack
(plan §2.4: "10–25 NDCG points on BEIR"). We default to the free,
local ``BAAI/bge-reranker-v2-m3`` via ``sentence-transformers``;
managed Cohere / Voyage backends are one-line subclass swaps.

Graceful degradation: when ``sentence-transformers`` isn't installed
or the model can't load, ``CrossEncoderReranker.run`` returns the
input unchanged. That way the rest of the pipeline stays useful even
on a stripped-down install.
"""
from __future__ import annotations

import threading
import warnings
from typing import Any

from .types import Hit

# Optional dep — guard the import so the rest of the pipeline still loads.
try:
    from sentence_transformers import CrossEncoder  # type: ignore
    _HAS_CE = True
except Exception:  # noqa: BLE001
    CrossEncoder = None  # type: ignore[assignment,misc]
    _HAS_CE = False


class CrossEncoderReranker:
    """Score query/doc pairs with a cross-encoder; sort by score.

    Loaded lazily on first call so a pipeline that never exercises
    rerank doesn't pay the model-load cost.
    """

    # DEFAULT_MODEL = "BAAI/bge-reranker-v2-m3"
    DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # bge-reranker-v2-m3 truncates above ≈ 512 tokens; 2 000 chars is safely
    # under that limit and keeps the per-pair cost predictable.
    DOC_CHARS = 2_000
    _XLMR_DEPRECATION_RE = (
        r"`encoder_attention_mask` is deprecated.*"
        r"XLMRobertaSdpaSelfAttention\.forward"
    )

    def __init__(self, model: str = DEFAULT_MODEL, *, batch_size: int = 32) -> None:
        self.model_name = model
        self.batch_size = batch_size
        self._model: Any = None
        self._lock = threading.Lock()
        self._failed = False

    # ---------- public ----------

    def is_available(self) -> bool:
        return _HAS_CE and not self._failed

    def run(self, query: str, candidates: list[Hit], top_n: int = 20) -> list[Hit]:
        if not candidates or top_n <= 0:
            return list(candidates)[:top_n]
        if not self.is_available() or not query.strip():
            return list(candidates)[:top_n]
        ce = self._ensure_model()
        if ce is None:
            return list(candidates)[:top_n]
        pairs = [(query, self._truncate(c.text or "")) for c in candidates]
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=self._XLMR_DEPRECATION_RE,
                    category=FutureWarning,
                )
                scores = ce.predict(pairs, batch_size=self.batch_size,
                                    show_progress_bar=False)
        except Exception:                              # noqa: BLE001
            self._failed = True
            return list(candidates)[:top_n]
        # Stamp scores, sort, slice.
        out = list(candidates)
        for c, s in zip(out, scores):
            c.rerank_score = float(s)
        out.sort(key=lambda h: -h.rerank_score)
        for i, h in enumerate(out):
            h.rank = i
        return out[:top_n]

    # ---------- adaptive-k (§2.4.3) ----------

    @staticmethod
    def adaptive_k(reranked: list[Hit], *, k_min: int = 3, k_max: int = 12,
                   drop_ratio: float = 0.5) -> int:
        """Pick k by the rerank-score gap.

        Easy queries (one obvious chunk) collapse to ``k_min``; hard
        ones (six relevant files) get up to ``k_max``. ``drop_ratio``
        is the fraction of the top score below which we cut.
        """
        if not reranked:
            return 0
        top = reranked[0].rerank_score or reranked[0].score
        if not top:
            return min(k_min, len(reranked))
        threshold = top * drop_ratio
        for i, r in enumerate(reranked):
            cur = r.rerank_score or r.score
            if cur < threshold:
                return max(k_min, min(i, k_max))
        return min(len(reranked), k_max)

    # ---------- internals ----------

    @classmethod
    def _truncate(cls, text: str, n: int | None = None) -> str:
        n = n if n is not None else cls.DOC_CHARS
        return text if len(text) <= n else text[:n]

    def _ensure_model(self) -> Any:
        if self._model is not None or not _HAS_CE:
            return self._model
        with self._lock:
            if self._model is None and _HAS_CE:
                try:
                    self._model = CrossEncoder(self.model_name, max_length=512)  # type: ignore[misc]
                except Exception:                      # noqa: BLE001
                    self._failed = True
                    self._model = None
        return self._model
