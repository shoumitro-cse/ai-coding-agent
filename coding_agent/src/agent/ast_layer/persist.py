"""ast_layer/persist.py — `IndexStore` (SQLite) for the SymbolIndex (§3.12)."""
from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from pathlib import Path

from .index import SymbolIndex
from .types import Symbol


SCHEMA_VERSION = "1"

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS symbols (
    fqn   TEXT PRIMARY KEY,
    name  TEXT NOT NULL,
    file  TEXT NOT NULL,
    blob  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_symbols_name ON symbols(name);
CREATE INDEX IF NOT EXISTS idx_symbols_file ON symbols(file);

CREATE TABLE IF NOT EXISTS calls (
    caller TEXT NOT NULL,
    callee TEXT NOT NULL,
    file   TEXT NOT NULL,
    line   INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_calls_callee ON calls(callee);
CREATE INDEX IF NOT EXISTS idx_calls_caller ON calls(caller);
CREATE INDEX IF NOT EXISTS idx_calls_file   ON calls(file);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);
"""


class IndexStore:
    """SQLite-backed persistence for :class:`SymbolIndex`.

    The on-disk store is a fast warm cache; the in-memory index is the
    source of truth. Stale or schema-mismatched files are ignored on
    load so the caller can just rebuild.
    """

    SCHEMA_VERSION = SCHEMA_VERSION
    SCHEMA_SQL = _SCHEMA_SQL

    def __init__(self, path: str | Path = ".agent/symbols.sqlite") -> None:
        self.path = Path(path)

    # ---------- write path ----------

    def save(self, idx: SymbolIndex) -> str:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            self.path.unlink()                       # full rebuild

        conn = sqlite3.connect(str(self.path))
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.executescript(self.SCHEMA_SQL)
            with conn:
                conn.execute(
                    "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                    ("schema_version", self.SCHEMA_VERSION),
                )
                conn.executemany(
                    "INSERT OR REPLACE INTO symbols(fqn, name, file, blob) VALUES (?, ?, ?, ?)",
                    (
                        (s.fqn, s.name, s.file, json.dumps(asdict(s)))
                        for s in idx.by_fqn.values()
                    ),
                )
                conn.executemany(
                    "INSERT INTO calls(caller, callee, file, line) VALUES (?, ?, ?, ?)",
                    idx.calls,
                )
        finally:
            conn.close()
        return str(self.path)

    # ---------- read path ----------

    def load(self) -> SymbolIndex | None:
        if not self.path.exists():
            return None
        conn = sqlite3.connect(str(self.path))
        try:
            cur = conn.execute("SELECT value FROM meta WHERE key = ?", ("schema_version",))
            row = cur.fetchone()
            if not row or row[0] != self.SCHEMA_VERSION:
                return None
            idx = SymbolIndex()
            for (blob,) in conn.execute("SELECT blob FROM symbols"):
                data = json.loads(blob)
                idx.add(Symbol(**data))
            for caller, callee, file, line in conn.execute(
                "SELECT caller, callee, file, line FROM calls"
            ):
                idx.calls.append((caller, callee, file, line))
        finally:
            conn.close()
        return idx
