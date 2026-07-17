"""memory/facts.py — `FactStore` (plan §6.4).

Pinned key/value facts: project conventions, repo paths, project
dialect ("use 4-space indent"), etc. Plain key/value table in SQLite;
never auto-evicted by the rolling window.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path


class FactStore:
    _DDL = """
        CREATE TABLE IF NOT EXISTS facts (
            key   TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            ts    REAL DEFAULT (strftime('%s','now'))
        );
    """

    def __init__(self, db: sqlite3.Connection | Path | str) -> None:
        if isinstance(db, sqlite3.Connection):
            self._con = db
            self._owns_con = False
        else:
            p = Path(db)
            p.parent.mkdir(parents=True, exist_ok=True)
            self._con = sqlite3.connect(p, isolation_level=None,
                                         check_same_thread=False)
            self._con.execute("PRAGMA journal_mode=WAL")
            self._owns_con = True
        self._con.execute(self._DDL)

    # ---------- public ----------

    def set(self, key: str, value: str) -> None:
        self._con.execute(
            "INSERT INTO facts(key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value, "
            "ts = strftime('%s','now')",
            (str(key), str(value)),
        )

    def get(self, key: str, default: str | None = None) -> str | None:
        row = self._con.execute(
            "SELECT value FROM facts WHERE key = ?", (str(key),),
        ).fetchone()
        return row[0] if row else default

    def get_all(self) -> dict[str, str]:
        rows = self._con.execute(
            "SELECT key, value FROM facts ORDER BY key ASC"
        ).fetchall()
        return {k: v for k, v in rows}

    def delete(self, key: str) -> None:
        self._con.execute("DELETE FROM facts WHERE key = ?", (str(key),))

    def __len__(self) -> int:
        (n,) = self._con.execute("SELECT COUNT(*) FROM facts").fetchone()
        return int(n)

    def close(self) -> None:
        if self._owns_con:
            try: self._con.close()
            except Exception: pass                          # noqa: BLE001
