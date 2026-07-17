"""index/embedder_local.py — `LocalEmbedder` (fastembed ONNX). Skeleton."""
from __future__ import annotations

from agent.index.embedder import Embedder


class LocalEmbedder(Embedder):
    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self._model_name = model
        self.dimension = 384
        self._model = None  # lazy

    def embed(self, texts: list[str]) -> list[list[float]]:
        if self._model is None:
            try:
                from fastembed import TextEmbedding
            except ImportError as e:
                raise RuntimeError("install with `pip install -e .[rag]`") from e
            self._model = TextEmbedding(model_name=self._model_name)
        return [list(v) for v in self._model.embed(texts)]
