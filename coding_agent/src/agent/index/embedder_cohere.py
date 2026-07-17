"""index/embedder_cohere.py — `CohereEmbedder` (plan §1.5.2).

Opt-in paid backend; selected via ``[embedding] backend = "cohere"``.
Implements the same contract as `LocalEmbedder` / `OpenAIEmbedder`.

Cohere requires an `input_type` per call — for code-search use the
``search_document`` mode at index time and ``search_query`` at query
time. We default to ``search_document`` because the indexer is the
99% caller; pass ``input_type="search_query"`` from the RAG pipeline
when embedding the user query.
"""
from __future__ import annotations

import os
import time
from typing import Iterable

from agent.index.embedder import Embedder


_DIM_BY_MODEL: dict[str, int] = {
    "embed-english-v3.0":      1024,
    "embed-multilingual-v3.0": 1024,
    "embed-english-light-v3.0": 384,
    "embed-english-v2.0":      4096,
}


class CohereEmbedder(Embedder):
    """Wraps ``cohere.Client.embed()`` with bounded retries."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "embed-english-v3.0",
        *,
        input_type: str = "search_document",
        batch: int = 96,
        max_retries: int = 3,
    ) -> None:
        self._api_key   = api_key or os.environ.get("COHERE_API_KEY")
        self._model     = model
        self._input     = input_type
        self._batch     = max(1, batch)
        self._retries   = max(0, max_retries)
        self.dimension  = _DIM_BY_MODEL.get(model, 1024)
        self._client    = None               # lazy

    # ---------- Embedder API ----------

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        client = self._ensure_client()
        out: list[list[float]] = []
        for batch in self._batches(texts, self._batch):
            out.extend(self._embed_batch(client, list(batch)))
        return out

    # ---------- internals ----------

    def _ensure_client(self):
        if self._client is not None:
            return self._client
        try:
            import cohere                                  # type: ignore
        except ImportError as e:
            raise RuntimeError(
                "CohereEmbedder needs `pip install cohere`."
            ) from e
        if not self._api_key:
            raise RuntimeError(
                "CohereEmbedder: no api_key (set COHERE_API_KEY or pass api_key=...)."
            )
        # `Client` works for v4 SDK; v5 prefers `ClientV2` but both
        # expose ``embed(texts=[...], model=..., input_type=...)``.
        Client = getattr(cohere, "ClientV2", None) or cohere.Client
        self._client = Client(self._api_key)
        return self._client

    def _embed_batch(self, client, texts: list[str]) -> list[list[float]]:
        last_err: Exception | None = None
        for attempt in range(self._retries + 1):
            try:
                resp = client.embed(
                    texts=texts, model=self._model, input_type=self._input,
                    embedding_types=["float"],
                )
                # v4: resp.embeddings → list[list[float]]
                # v5: resp.embeddings.float_ → list[list[float]]
                emb = getattr(resp, "embeddings", resp)
                vecs = getattr(emb, "float_", None) or getattr(emb, "float", None) or emb
                return [list(v) for v in vecs]
            except Exception as e:                          # noqa: BLE001
                last_err = e
                if attempt >= self._retries:
                    break
                time.sleep(min(2 ** attempt, 8))
        raise RuntimeError(f"CohereEmbedder failed after retries: {last_err}")

    @staticmethod
    def _batches(seq: list[str], n: int) -> Iterable[list[str]]:
        for i in range(0, len(seq), n):
            yield seq[i:i + n]
