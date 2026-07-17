"""index/store_qdrant.py — `QdrantStore` (plan §1.7).

Opt-in vector backend; selected via ``[index] backend = "qdrant"``.

Qdrant runs as a separate process — either a local server (default
``http://localhost:6333``) or Qdrant Cloud. We point at it via URL or
fall back to the embedded ``:memory:`` mode for unit tests.

Persistence is server-side, so :meth:`persist` is a no-op (kept for
ABC compliance).
"""
from __future__ import annotations

from agent.index.store import VectorStore


class QdrantStore(VectorStore):
    def __init__(
        self,
        url: str = "http://localhost:6333",
        collection: str = "agent",
        *,
        api_key: str | None = None,
        dim: int | None = None,
    ) -> None:
        self._url = url
        self._coll = collection
        self._api_key = api_key
        self._dim = dim
        self._client = None
        self._meta_by_id: dict[str, dict] = {}
        self._coll_ready = False

    # ---------- VectorStore API ----------

    def add(self, ids: list[str], vectors: list[list[float]],
            metas: list[dict] | None = None) -> None:
        if not ids:
            return
        client = self._ensure_client()
        if self._dim is None and vectors:
            self._dim = len(vectors[0])
        self._ensure_coll(client)
        metas = metas or [{} for _ in ids]
        try:
            from qdrant_client import models as qm        # type: ignore
        except ImportError:                                # pragma: no cover
            qm = None
        points = []
        for pid, vec, meta in zip(ids, vectors, metas):
            payload = dict(meta or {})
            payload["_doc_id"] = pid
            point = (qm.PointStruct(id=self._qid(pid), vector=list(vec), payload=payload)
                     if qm else {"id": self._qid(pid), "vector": list(vec),
                                  "payload": payload})
            points.append(point)
            self._meta_by_id[pid] = meta
        client.upsert(collection_name=self._coll, points=points, wait=True)

    def search(self, vector: list[float], k: int = 20
               ) -> list[tuple[str, float]]:
        client = self._ensure_client()
        if not self._coll_ready:
            return []
        try:
            # qdrant-client ≥ 1.10 prefers `query_points`; fall back to `search`.
            if hasattr(client, "query_points"):
                qp = client.query_points(
                    collection_name=self._coll,
                    query=list(vector),
                    limit=int(k),
                    with_payload=True,
                )
                res = getattr(qp, "points", qp)
            else:
                res = client.search(
                    collection_name=self._coll,
                    query_vector=list(vector),
                    limit=int(k),
                    with_payload=True,
                )
        except Exception:                                   # noqa: BLE001
            return []
        out: list[tuple[str, float]] = []
        for hit in res:
            payload = getattr(hit, "payload", {}) or {}
            doc_id = payload.get("_doc_id") or str(getattr(hit, "id", ""))
            out.append((str(doc_id), float(getattr(hit, "score", 0.0))))
        return out

    def persist(self) -> None:                             # pragma: no cover
        return  # server-side

    # ---------- helpers ----------

    def __len__(self) -> int:
        client = self._ensure_client()
        if not self._coll_ready:
            return 0
        try:
            info = client.get_collection(self._coll)
            return int(getattr(info, "points_count", 0) or 0)
        except Exception:                                   # noqa: BLE001
            return 0

    def get_meta(self, doc_id: str) -> dict | None:
        return self._meta_by_id.get(doc_id)

    def reset(self) -> None:
        if self._client is None:
            return
        try:
            self._client.delete_collection(self._coll)
        except Exception:                                   # noqa: BLE001
            pass
        self._coll_ready = False
        self._meta_by_id.clear()

    # ---------- internals ----------

    def _ensure_client(self):
        if self._client is not None:
            return self._client
        try:
            from qdrant_client import QdrantClient         # type: ignore
        except ImportError as e:
            raise RuntimeError(
                "QdrantStore needs `pip install qdrant-client`."
            ) from e
        if self._url in (":memory:", "memory"):
            self._client = QdrantClient(":memory:")
        else:
            self._client = QdrantClient(url=self._url, api_key=self._api_key)
        return self._client

    def _ensure_coll(self, client) -> None:
        if self._coll_ready:
            return
        try:
            from qdrant_client import models as qm        # type: ignore
        except ImportError:                                # pragma: no cover
            qm = None
        try:
            existing = {c.name for c in client.get_collections().collections}
        except Exception:                                   # noqa: BLE001
            existing = set()
        if self._coll not in existing:
            if qm is None or self._dim is None:
                raise RuntimeError(
                    "QdrantStore: cannot create collection without dim/qdrant_client.models."
                )
            client.create_collection(
                collection_name=self._coll,
                vectors_config=qm.VectorParams(size=int(self._dim),
                                               distance=qm.Distance.COSINE),
            )
        self._coll_ready = True

    @staticmethod
    def _qid(s: str) -> int | str:
        """Qdrant accepts ``int`` or UUID-shaped str ids. We hash arbitrary
        chunk-ids into a stable 63-bit positive int so the upsert never
        rejects a non-UUID id."""
        if isinstance(s, int):
            return s
        h = 0
        for ch in s.encode("utf-8"):
            h = (h * 1315423911) ^ ch
            h &= (1 << 63) - 1
        return h
