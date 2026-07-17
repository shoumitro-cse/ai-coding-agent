"""index/store_faiss.py — `FaissStore` (plan §1.7).

Opt-in vector backend; selected via ``[index] backend = "faiss"``.

FAISS is in-process, fast, and dependency-free at runtime once
`faiss-cpu` is installed. We use ``IndexFlatIP`` over L2-normalised
vectors so the inner-product score is cosine similarity (matches
`NumpyCosineStore`'s scoring).

A small JSON sidecar holds the ID → metadata map so we don't have to
keep two indices in sync; FAISS itself stores no IDs.
"""
from __future__ import annotations

import json
from pathlib import Path

from agent.index.store import VectorStore


class FaissStore(VectorStore):
    _INDEX_FILE = "faiss.index"
    _META_FILE  = "faiss_meta.jsonl"

    def __init__(self, persist_path: str, dim: int | None = None,
                 collection: str = "agent") -> None:
        self._dir = Path(persist_path)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._dim = dim
        self._coll = collection                            # reserved
        self._index = None
        self._ids: list[str] = []
        self._metas: list[dict] = []
        self._idx_by_id: dict[str, int] = {}
        self._load()

    # ---------- VectorStore API ----------

    def add(self, ids: list[str], vectors: list[list[float]],
            metas: list[dict] | None = None) -> None:
        if not ids:
            return
        np = self._numpy()
        faiss = self._faiss()
        vecs = np.asarray(vectors, dtype=np.float32)
        if vecs.ndim != 2:
            raise ValueError(f"vectors must be 2-D, got shape {vecs.shape!r}")
        # L2-normalise so IP == cosine.
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        vecs = (vecs / norms).astype(np.float32, copy=False)
        if self._index is None:
            self._dim = vecs.shape[1] if self._dim is None else self._dim
            self._index = faiss.IndexFlatIP(self._dim)
        if vecs.shape[1] != self._dim:
            raise ValueError(
                f"FaissStore: vector dim {vecs.shape[1]} != index dim {self._dim}"
            )
        metas = metas or [{} for _ in ids]
        # FAISS doesn't natively support upsert — we rebuild on collisions.
        if any(i in self._idx_by_id for i in ids):
            self._upsert_rebuild(ids, vecs, metas, faiss, np)
        else:
            self._index.add(vecs)
            for i, m in zip(ids, metas):
                self._idx_by_id[i] = len(self._ids)
                self._ids.append(i)
                self._metas.append(m)

    def search(self, vector: list[float], k: int = 20
               ) -> list[tuple[str, float]]:
        if self._index is None or self._index.ntotal == 0:
            return []
        np = self._numpy()
        q = np.asarray([vector], dtype=np.float32)
        nrm = float(np.linalg.norm(q))
        if nrm > 0: q = q / nrm
        k = min(k, self._index.ntotal)
        scores, idxs = self._index.search(q, k)
        out: list[tuple[str, float]] = []
        for i, s in zip(idxs[0], scores[0]):
            if 0 <= i < len(self._ids):
                out.append((self._ids[int(i)], float(s)))
        return out

    def persist(self) -> None:
        if self._index is None:
            return
        faiss = self._faiss()
        faiss.write_index(self._index, str(self._dir / self._INDEX_FILE))
        with (self._dir / self._META_FILE).open("w", encoding="utf-8") as f:
            for i, m in zip(self._ids, self._metas):
                f.write(json.dumps({"id": i, "meta": m},
                                   ensure_ascii=False) + "\n")

    # ---------- helpers ----------

    def __len__(self) -> int:
        return len(self._ids)

    def get_meta(self, doc_id: str) -> dict | None:
        n = self._idx_by_id.get(doc_id)
        return self._metas[n] if n is not None else None

    def reset(self) -> None:
        self._index = None
        self._ids.clear()
        self._metas.clear()
        self._idx_by_id.clear()
        for f in (self._dir / self._INDEX_FILE, self._dir / self._META_FILE):
            try: f.unlink()
            except OSError: pass

    # ---------- internals ----------

    @staticmethod
    def _numpy():
        try:
            import numpy as np                              # type: ignore
            return np
        except ImportError as e:
            raise RuntimeError("FaissStore needs `pip install numpy`.") from e

    @staticmethod
    def _faiss():
        try:
            import faiss                                    # type: ignore
            return faiss
        except ImportError as e:
            raise RuntimeError(
                "FaissStore needs `pip install faiss-cpu` (or faiss-gpu)."
            ) from e

    def _upsert_rebuild(self, ids, vecs, metas, faiss, np) -> None:
        """Rare path: id-collision means full rebuild from scratch."""
        # Capture existing rows we want to keep.
        keep_ids:    list[str]  = []
        keep_metas:  list[dict] = []
        keep_vecs:   list = []
        new_set = set(ids)
        if self._index is not None and self._index.ntotal:
            existing = self._index.reconstruct_n(0, self._index.ntotal)
            for i, m, v in zip(self._ids, self._metas, existing):
                if i in new_set:
                    continue
                keep_ids.append(i); keep_metas.append(m); keep_vecs.append(v)

        # Reset + add merged set.
        self._index = faiss.IndexFlatIP(self._dim)
        self._ids.clear(); self._metas.clear(); self._idx_by_id.clear()
        if keep_ids:
            arr = np.stack(keep_vecs).astype(np.float32, copy=False)
            self._index.add(arr)
            for i, m in zip(keep_ids, keep_metas):
                self._idx_by_id[i] = len(self._ids)
                self._ids.append(i); self._metas.append(m)
        self._index.add(vecs)
        for i, m in zip(ids, metas):
            self._idx_by_id[i] = len(self._ids)
            self._ids.append(i); self._metas.append(m)

    def _load(self) -> None:
        idx_path = self._dir / self._INDEX_FILE
        meta_path = self._dir / self._META_FILE
        if not idx_path.exists():
            return
        try:
            faiss = self._faiss()
        except RuntimeError:
            return
        try:
            self._index = faiss.read_index(str(idx_path))
        except Exception:                                   # noqa: BLE001
            self._index = None
            return
        if meta_path.exists():
            for line in meta_path.read_text(encoding="utf-8").splitlines():
                if not line.strip(): continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                self._idx_by_id[row["id"]] = len(self._ids)
                self._ids.append(row["id"])
                self._metas.append(row.get("meta", {}))
        if self._dim is None and self._index is not None:
            self._dim = int(self._index.d)
