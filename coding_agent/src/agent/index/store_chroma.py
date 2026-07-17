"""index/store_chroma.py — `ChromaStore` (plan §1.7).

Opt-in vector backend; selected via ``[index] backend = "chroma"``.
`chromadb` is imported lazily so the default `NumpyCosineStore` path
doesn't pull HNSW into memory.

Conforms to the same `VectorStore` ABC as `NumpyCosineStore`:
``add(ids, vectors, metas)`` / ``search(vector, k)`` / ``persist()``.
Chroma persists automatically when constructed with a ``persist_directory``
so :meth:`persist` is a no-op (kept for ABC compliance).
"""
from __future__ import annotations

from pathlib import Path

from agent.index.store import VectorStore


class ChromaStore(VectorStore):
    def __init__(self, persist_path: str, collection: str = "agent") -> None:
        self._path = str(persist_path)
        self._coll_name = collection
        self._client = None
        self._coll = None
        self._meta_by_id: dict[str, dict] = {}

    # ---------- VectorStore API ----------

    def add(self, ids: list[str], vectors: list[list[float]],
            metas: list[dict] | None = None) -> None:
        if not ids:
            return
        coll = self._ensure_coll()
        metas = metas or [{} for _ in ids]
        # Chroma metadata values must be primitives; flatten "span" → start/end.
        flat = [self._flatten_meta(m) for m in metas]
        # Chroma upserts on existing ids.
        coll.upsert(ids=list(ids), embeddings=list(vectors), metadatas=flat)
        for i, m in zip(ids, metas):
            self._meta_by_id[i] = m

    def search(self, vector: list[float], k: int = 20
               ) -> list[tuple[str, float]]:
        coll = self._ensure_coll()
        try:
            n = coll.count()
        except Exception:                                   # noqa: BLE001
            n = k
        k = max(1, min(k, n)) if n else k
        res = coll.query(query_embeddings=[list(vector)], n_results=k)
        ids = (res.get("ids") or [[]])[0]
        # Chroma returns L2 squared by default; smaller = better.
        # Convert to a "higher = better" similarity in [0, 1] band:
        # `sim = 1 / (1 + dist)` — monotonic, simple.
        dists = (res.get("distances") or [[0.0] * len(ids)])[0]
        return [(i, 1.0 / (1.0 + float(d))) for i, d in zip(ids, dists)]

    def persist(self) -> None:                             # pragma: no cover
        # PersistentClient flushes on every write since chroma 0.4.x.
        return

    # ---------- helpers used by §1 reindex / §2 retrievers ----------

    def __len__(self) -> int:
        coll = self._ensure_coll()
        try:
            return int(coll.count())
        except Exception:                                   # noqa: BLE001
            return 0

    def get_meta(self, doc_id: str) -> dict | None:
        if doc_id in self._meta_by_id:
            return self._meta_by_id[doc_id]
        coll = self._ensure_coll()
        try:
            res = coll.get(ids=[doc_id])
        except Exception:                                   # noqa: BLE001
            return None
        metas = res.get("metadatas") or []
        return metas[0] if metas else None

    def reset(self) -> None:
        if self._client is None:
            return
        try:
            self._client.delete_collection(self._coll_name)
        except Exception:                                   # noqa: BLE001
            pass
        self._coll = None
        self._meta_by_id.clear()

    # ---------- internals ----------

    def _ensure_coll(self):
        if self._coll is not None:
            return self._coll
        try:
            import chromadb                                # type: ignore
        except ImportError as e:
            raise RuntimeError(
                "ChromaStore needs `pip install chromadb`."
            ) from e
        Path(self._path).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=self._path)
        self._coll = self._client.get_or_create_collection(
            name=self._coll_name, metadata={"hnsw:space": "cosine"},
        )
        return self._coll

    @staticmethod
    def _flatten_meta(m: dict) -> dict:
        """Chroma rejects non-scalar metadata values *and* empty dicts."""
        out: dict = {}
        for k, v in (m or {}).items():
            if v is None:
                continue                                       # chroma rejects None
            if isinstance(v, (str, int, float, bool)):
                out[k] = v
            elif isinstance(v, (list, tuple)):
                if len(v) == 2 and all(isinstance(x, (int, float)) for x in v):
                    out[f"{k}_start"], out[f"{k}_end"] = v[0], v[1]
                else:
                    out[k] = ",".join(str(x) for x in v)
            else:
                out[k] = str(v)
        if not out:
            out["_"] = ""                                      # chroma needs ≥ 1 key
        return out
