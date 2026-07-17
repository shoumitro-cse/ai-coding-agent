"""index/embed_cache.py — `EmbedCache` (plan §1.5.3).

sqlite-backed ``sha → vector`` map. Identical chunks (license headers,
codegen boilerplate) cost exactly **one** embedding across the whole
project; a Ctrl-C in the middle of a 10-minute index doesn't waste
work because every cache hit is a free re-embed.

WAL mode + best-effort error swallowing so a corrupt cache never
blocks indexing — worst case it degrades to an unconditional rebuild.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

try:
    import numpy as _np
except ImportError:                                  # pragma: no cover
    _np = None


class EmbedCache:
    """Survives restarts; safe for concurrent readers via WAL."""

    def __init__(self, path: str | Path = ".agent/embed-cache.db") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path), isolation_level=None,
                                  check_same_thread=False)
        try:
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute(
                "CREATE TABLE IF NOT EXISTS emb ("
                "  sha   TEXT NOT NULL,"
                "  model TEXT NOT NULL,"
                "  vec   BLOB NOT NULL,"
                "  PRIMARY KEY (sha, model)"
                ")"
            )
        except sqlite3.DatabaseError:                # pragma: no cover
            pass

    # ---------- public API ----------

    def get(self, sha: str, model: str) -> list[float] | None:
        try:
            row = self.db.execute(
                "SELECT vec FROM emb WHERE sha=? AND model=?",
                (sha, model)).fetchone()
        except sqlite3.DatabaseError:
            return None
        if row is None:
            return None
        blob = row[0]
        if _np is not None:
            try:
                return _np.frombuffer(blob, dtype=_np.float32).tolist()
            except (ValueError, TypeError):
                pass
        try:
            return list(json.loads(blob.decode("utf-8")))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None

    def put(self, sha: str, model: str, vec) -> None:
        if _np is not None:
            blob = _np.asarray(list(vec), dtype=_np.float32).tobytes()
        else:                                        # pragma: no cover
            blob = json.dumps(list(vec)).encode("utf-8")
        try:
            self.db.execute(
                "INSERT OR REPLACE INTO emb (sha, model, vec) VALUES (?,?,?)",
                (sha, model, blob))
        except sqlite3.DatabaseError:                # pragma: no cover
            pass

    def close(self) -> None:
        try: self.db.close()
        except sqlite3.DatabaseError: pass


__all__ = ["EmbedCache"]
