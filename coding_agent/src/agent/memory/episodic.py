"""memory/episodic.py — `EpisodicMemory` (plan §6.3).

Embed every tool result + assistant turn; vector-search on demand.

The class is decoupled from any specific embedder/store via the
:class:`agent.index.embedder.Embedder` and
:class:`agent.index.store.VectorStore` ABCs, so the default
free-offline backend (``LocalEmbedder + NumpyCosineStore``) and any
paid swap (e.g. Faiss / Qdrant) plug in identically.
"""
from __future__ import annotations

import time
import uuid

from agent.memory.types import Turn


class EpisodicMemory:
    def __init__(self, store, embedder) -> None:
        self._store    = store
        self._embedder = embedder
        self._meta_by_id: dict[str, Turn] = {}

    # ---------- public ----------

    def remember(self, t: Turn) -> str | None:
        """Embed + store a single turn. Returns the doc-id, or ``None``
        when episodic recall is disabled (no store/embedder wired)."""
        if self._store is None or self._embedder is None:
            return None
        text = (t.content or "").strip()
        if not text:
            return None
        doc_id = self._make_id(t)
        try:
            vec = self._embedder.embed([text])[0]
        except Exception:                                   # noqa: BLE001
            return None
        meta = {"role": t.role, "tool": t.tool or "", "ts": float(t.ts)}
        try:
            self._store.add([doc_id], [list(vec)], [meta])
        except Exception:                                   # noqa: BLE001
            return None
        self._meta_by_id[doc_id] = t
        return doc_id

    def recall(self, query: str, k: int = 5) -> list[Turn]:
        """Return the top-``k`` semantically-similar turns for ``query``."""
        if self._store is None or self._embedder is None:
            return []
        q = (query or "").strip()
        if not q or k <= 0:
            return []
        try:
            qvec = self._embedder.embed([q])[0]
            hits = self._store.search(list(qvec), k=int(k))
        except Exception:                                   # noqa: BLE001
            return []
        out: list[Turn] = []
        for doc_id, _score in hits:
            t = self._meta_by_id.get(doc_id)
            if t is not None:
                out.append(t)
        return out

    def __len__(self) -> int:
        if hasattr(self._store, "__len__"):
            try: return int(len(self._store))                # type: ignore[arg-type]
            except Exception: pass                          # noqa: BLE001
        return len(self._meta_by_id)

    # ---------- internals ----------

    @staticmethod
    def _make_id(t: Turn) -> str:
        # Stable-ish id: timestamp prefix + uuid suffix so multiple
        # remembrances at the same `ts` don't collide.
        return f"ep-{int(t.ts * 1000):013d}-{uuid.uuid4().hex[:8]}"
