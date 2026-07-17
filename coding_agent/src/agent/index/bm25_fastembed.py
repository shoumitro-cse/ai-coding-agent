"""index/bm25_fastembed.py — `FastembedBM25Index`.

Sparse companion to the dense store. Uses ``fastembed.SparseTextEmbedding``
with the ``Qdrant/bm25`` model — same ONNX runtime as ``LocalEmbedder``,
no PyTorch dep. Documents are stored as ``(indices, values)`` pairs and
scored via sparse dot-product.
"""
from __future__ import annotations

from agent.index.bm25 import BM25Index


class FastembedBM25Index(BM25Index):
    def __init__(self, model: str = "Qdrant/bm25") -> None:
        self._model_name = model
        self._model = None                                         # lazy
        self._ids:     list[str]                       = []
        self._docs:    list[tuple[list[int], list[float]]] = []    # per-doc sparse vector

    # ---------- BM25Index API ----------

    def index(self, docs: list[tuple[str, str]]) -> None:
        if not docs:
            self._ids = []
            self._docs = []
            return
        model = self._load_model()
        self._ids   = [d[0] for d in docs]
        texts       = [d[1] for d in docs]
        # fastembed returns SparseEmbedding with .indices / .values numpy arrays.
        self._docs = [
            (list(map(int, e.indices)), list(map(float, e.values)))
            for e in model.embed(texts)
        ]

    def search(self, query: str, k: int = 20) -> list[tuple[str, float]]:
        if not self._docs:
            return []
        model = self._load_model()
        q_iter = model.query_embed([query])
        q = next(iter(q_iter))
        q_map: dict[int, float] = {int(i): float(v) for i, v in zip(q.indices, q.values)}
        if not q_map:
            return []
        scored: list[tuple[str, float]] = []
        for doc_id, (indices, values) in zip(self._ids, self._docs):
            s = 0.0
            for idx, val in zip(indices, values):
                qv = q_map.get(idx)
                if qv is not None:
                    s += qv * val
            if s > 0.0:
                scored.append((doc_id, s))
        scored.sort(key=lambda t: t[1], reverse=True)
        return scored[:k]

    # ---------- internals ----------

    def _load_model(self):
        if self._model is None:
            try:
                from fastembed import SparseTextEmbedding
            except ImportError as e:
                raise RuntimeError(
                    "FastembedBM25Index requires `fastembed` — install with "
                    "`pip install -e .[rag]` or pick the rank_bm25 backend."
                ) from e
            self._model = SparseTextEmbedding(model_name=self._model_name)
        return self._model
