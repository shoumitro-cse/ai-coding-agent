"""core/rag/cache.py — sqlite caches (plan §2.11).

Two caches with very different lifetimes:

* :class:`QueryEmbedCache` — ``sha1(query|model) → vector``. Lives
  forever; embeddings are deterministic.
* :class:`QueryCache`      — ``sha1(query|head|version|flags) → result``
  with a TTL. Short by default because the index changes underneath.

Both use sqlite WAL so concurrent reads never block. Failures (file
permissions, schema mismatch) are swallowed — the caches are an
optimisation, not a correctness gate.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Iterable

try:
    import numpy as np                                 # type: ignore
    _HAS_NP = True
except Exception:                                       # noqa: BLE001
    np = None                                           # type: ignore[assignment]
    _HAS_NP = False


class _SqliteCache:
    """Shared sqlite-WAL bootstrap for both query caches."""

    @staticmethod
    def _connect(path: str) -> sqlite3.Connection | None:
        try:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(path, isolation_level=None,
                                   check_same_thread=False)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            return conn
        except sqlite3.Error:
            return None


# ---------- query embedding cache ----------

class QueryEmbedCache(_SqliteCache):
    """``sha1(query|model) → float32 vector``.  Never expires.

    **Why:** The embedding model call (fastembed / OpenAI / Cohere) costs
    5–50 ms per query.  Embeddings are deterministic — same model + same
    text always produces the identical vector — so caching is lossless.

    **When it hits:** ``DenseRetriever.run()`` checks this cache before
    calling ``embedder.embed([query])``.  On hit the model call is skipped
    entirely (<0.1 ms sqlite read).  On miss the freshly computed vector
    is stored for all future calls with the same query + model pair.

    **Key invalidation:** Switching the embedding model changes the
    ``model`` component of the key, so stale vectors from a prior model
    are never reused.

    Storage: ``qembed.sqlite`` table ``qe(key TEXT PK, vec BLOB)``.
    Vec is ``float32`` bytes (numpy) or JSON list (no-numpy fallback).
    """

    def __init__(self, path: str = ".agent/qembed.sqlite") -> None:
        self._lock = threading.Lock()
        self._db = self._connect(path)
        if self._db is not None:
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS qe ("
                " key TEXT PRIMARY KEY, vec BLOB NOT NULL)"
            )

    @staticmethod
    def _key(query: str, model: str) -> str:
        return hashlib.sha1(f"{query}|{model}".encode("utf-8")).hexdigest()

    def get(self, query: str, model: str) -> list[float] | None:
        if self._db is None:
            return None
        with self._lock:
            row = self._db.execute(
                "SELECT vec FROM qe WHERE key=?", (self._key(query, model),),
            ).fetchone()
        if row is None:
            return None
        if _HAS_NP:
            return np.frombuffer(row[0], dtype=np.float32).tolist()
        # No numpy: store as JSON instead — handled by put().
        try:
            return json.loads(row[0])
        except (TypeError, ValueError):
            return None

    def put(self, query: str, model: str, vec: Iterable[float]) -> None:
        if self._db is None:
            return
        if _HAS_NP:
            blob: bytes | str = np.asarray(list(vec), dtype=np.float32).tobytes()
        else:
            blob = json.dumps(list(vec))
        with self._lock:
            try:
                self._db.execute(
                    "INSERT OR REPLACE INTO qe(key, vec) VALUES (?, ?)",
                    (self._key(query, model), blob),
                )
            except sqlite3.Error:
                pass


# ---------- query result cache ----------

class QueryCache(_SqliteCache):
    """Final assembled context, keyed by *every* knob that can change it.

    **Why:** The full 12-stage RAG pipeline (rewrite → retrieve → fuse →
    rerank → CRAG → boost → recency → MMR → graph → expand → pack → cache)
    takes 200–2000 ms per query.  This cache stores the final ``list[Hit]``
    so an identical query within the TTL window (default 1 hour) returns
    instantly from a single sqlite read.

    **When it hits:** ``RagPipeline.search()`` step 0 checks this cache
    before running any pipeline stage.  On hit the cached Hit list is
    returned directly (or wrapped in an envelope if ``return_meta=True``).
    On miss the pipeline runs all 12 stages, then step 12 writes the
    result for future calls.

    **Key = ``sha1(query | head | version | flags)``:**
    - ``query`` — the user's search text
    - ``head``  — git HEAD / index stamp (new commits invalidate)
    - ``version`` — index version counter (reindex invalidates)
    - ``flags`` — serialised RagConfig tunables (config change invalidates)

    **TTL:** 3600 s (1 hour).  Short because the code index changes as the
    user edits files; stale results would miss newly added code.

    Storage: ``qcache.sqlite`` table ``q(key TEXT PK, ts REAL, payload TEXT)``.
    Payload is ``json.dumps(list[hit_dict])``.
    """

    def __init__(self, path: str = ".agent/qcache.sqlite",
                 ttl_s: int = 3_600) -> None:
        self._lock = threading.Lock()
        self._db = self._connect(path)
        self._ttl = max(1, int(ttl_s))
        if self._db is not None:
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS q ("
                " key TEXT PRIMARY KEY, ts REAL NOT NULL, payload TEXT NOT NULL)"
            )

    @staticmethod
    def _key(query: str, head: str, version: int | str, flags: str) -> str:
        return hashlib.sha1(
            f"{query}|{head}|{version}|{flags}".encode("utf-8")
        ).hexdigest()

    def get(self, query: str, *, head: str = "", version: int | str = 0,
            flags: str = "") -> Any | None:
        if self._db is None:
            return None
        with self._lock:
            row = self._db.execute(
                "SELECT ts, payload FROM q WHERE key=?",
                (self._key(query, head, version, flags),),
            ).fetchone()
        if row is None or time.time() - row[0] > self._ttl:
            return None
        try:
            return json.loads(row[1])
        except (TypeError, ValueError):
            return None

    def put(self, query: str, payload: Any, *, head: str = "",
            version: int | str = 0, flags: str = "") -> None:
        if self._db is None:
            return
        with self._lock:
            try:
                self._db.execute(
                    "INSERT OR REPLACE INTO q(key, ts, payload) VALUES (?, ?, ?)",
                    (self._key(query, head, version, flags),
                     time.time(), json.dumps(payload, default=str)),
                )
            except sqlite3.Error:
                pass
