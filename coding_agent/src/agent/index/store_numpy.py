"""index/store_numpy.py — `NumpyCosineStore`.

Default vector store: L2-normalised float32 matrix in memory; cosine similarity
via a single matmul; persists to ``vectors.npz`` + ``meta.jsonl`` so
``rm -rf .agent/index/`` is a clean reset.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from agent.index.store import VectorStore


class NumpyCosineStore(VectorStore):
    _VEC_FILE  = "vectors.npz"
    _META_FILE = "meta.jsonl"

    def __init__(self, persist_dir: Path) -> None:
        self._dir = Path(persist_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._ids:   list[str]    = []
        self._metas: list[dict]   = []
        self._mat:   np.ndarray | None = None      # shape (N, D), L2-normalised
        self._load()

    # ---------- VectorStore API ----------

    def add(self, ids: list[str], vectors: list[list[float]], metas: list[dict] | None = None) -> None:
        if not ids:
            return
        if len(ids) != len(vectors):
            raise ValueError(f"ids/vectors length mismatch: {len(ids)} vs {len(vectors)}")
        metas = metas or [{} for _ in ids]
        if len(metas) != len(ids):
            raise ValueError("metas length must match ids")

        new = np.asarray(vectors, dtype=np.float32)
        new = self._normalise(new)
        self._mat = new if self._mat is None else np.vstack([self._mat, new])
        self._ids.extend(ids)
        self._metas.extend(metas)

    def search(self, vector: list[float], k: int = 20) -> list[tuple[str, float]]:
        if self._mat is None or len(self._ids) == 0:
            return []
        q = self._normalise(np.asarray(vector, dtype=np.float32).reshape(1, -1))
        scores = (self._mat @ q.T).ravel()                   # cosine, since both are unit
        k = min(k, scores.shape[0])
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(self._ids[i], float(scores[i])) for i in top]

    def persist(self) -> None:
        if self._mat is None:
            np.savez(self._dir / self._VEC_FILE, vectors=np.zeros((0, 0), dtype=np.float32))
        else:
            np.savez(self._dir / self._VEC_FILE, vectors=self._mat)
        with (self._dir / self._META_FILE).open("w", encoding="utf-8") as f:
            for i, m in zip(self._ids, self._metas):
                f.write(json.dumps({"id": i, "meta": m}, ensure_ascii=False) + "\n")

    # ---------- introspection helpers (used by Indexer / tests) ----------

    def reset(self) -> None:
        self._ids.clear()
        self._metas.clear()
        self._mat = None

    def __len__(self) -> int:
        return len(self._ids)

    def get_meta(self, doc_id: str) -> dict | None:
        try:
            return self._metas[self._ids.index(doc_id)]
        except ValueError:
            return None

    # ---------- internals ----------

    @staticmethod
    def _normalise(mat: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (mat / norms).astype(np.float32, copy=False)

    def _load(self) -> None:
        vec_path  = self._dir / self._VEC_FILE
        meta_path = self._dir / self._META_FILE
        if not vec_path.exists() or not meta_path.exists():
            return
        try:
            with np.load(vec_path) as data:
                mat = data["vectors"]
            ids:   list[str]  = []
            metas: list[dict] = []
            for line in meta_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                ids.append(row["id"])
                metas.append(row.get("meta", {}))
            if mat.size == 0 or mat.shape[0] != len(ids):
                return
            self._mat = mat.astype(np.float32, copy=False)
            self._ids = ids
            self._metas = metas
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            # Corrupt index → start fresh.
            self._mat = None
            self._ids.clear()
            self._metas.clear()
