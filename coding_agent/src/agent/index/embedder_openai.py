"""index/embedder_openai.py — `OpenAIEmbedder` (plan §1.5.2).

Opt-in paid backend; selected via ``[embedding] backend = "openai"``.
The `openai` SDK is imported lazily so the default free path doesn't
require it to be installed.

Honours the same ``Embedder.embed(texts) -> list[list[float]]`` contract
used by `LocalEmbedder`. Batches are bounded so we don't blow past
OpenAI's per-request input limit.
"""
from __future__ import annotations

import os
import time
from typing import Iterable

from agent.index.embedder import Embedder


_DIM_BY_MODEL: dict[str, int] = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}


class OpenAIEmbedder(Embedder):
    """Wraps ``openai.embeddings.create()`` with bounded retries.

    Passes ``api_key=None`` falls back to ``OPENAI_API_KEY`` env-var
    so call sites don't have to thread the secret through every layer.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "text-embedding-3-small",
        *,
        batch: int = 96,
        max_retries: int = 3,
    ) -> None:
        self._api_key  = api_key or os.environ.get("OPENAI_API_KEY")
        self._model    = model
        self._batch    = max(1, batch)
        self._retries  = max(0, max_retries)
        self.dimension = _DIM_BY_MODEL.get(model, 1536)
        self._client   = None              # lazy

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
            from openai import OpenAI                       # type: ignore
        except ImportError as e:
            raise RuntimeError(
                "OpenAIEmbedder needs `pip install openai`."
            ) from e
        if not self._api_key:
            raise RuntimeError(
                "OpenAIEmbedder: no api_key (set OPENAI_API_KEY or pass api_key=...)."
            )
        self._client = OpenAI(api_key=self._api_key)
        return self._client

    def _embed_batch(self, client, texts: list[str]) -> list[list[float]]:
        last_err: Exception | None = None
        for attempt in range(self._retries + 1):
            try:
                resp = client.embeddings.create(model=self._model, input=texts)
                return [list(d.embedding) for d in resp.data]
            except Exception as e:                          # noqa: BLE001
                last_err = e
                if attempt >= self._retries:
                    break
                time.sleep(min(2 ** attempt, 8))
        raise RuntimeError(f"OpenAIEmbedder failed after retries: {last_err}")

    @staticmethod
    def _batches(seq: list[str], n: int) -> Iterable[list[str]]:
        for i in range(0, len(seq), n):
            yield seq[i:i + n]
