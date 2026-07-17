"""memory/short_term.py — `ShortTermMemory` (plan §6.1).

Last-N raw turns; a SQLite ring buffer.

The buffer is bounded by :attr:`window`; older rows are pruned on every
:meth:`append`. This keeps the table tiny and the "recent N" query
trivially indexed.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from agent.memory.types import Turn


class ShortTermMemory:
    _DDL = """
        CREATE TABLE IF NOT EXISTS turns (
            id      INTEGER PRIMARY KEY AUTOINCREMENT,
            ts      REAL    NOT NULL,
            role    TEXT    NOT NULL,
            tool    TEXT,
            content TEXT    NOT NULL
        );
    """

    def __init__(self, db: sqlite3.Connection | Path | str, window: int = 12) -> None:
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
        self.window = max(1, int(window))

    # ---------- public ----------

    def append(self, t: Turn) -> int:
        cur = self._con.execute(
            "INSERT INTO turns(ts, role, tool, content) VALUES (?, ?, ?, ?)",
            (float(t.ts), str(t.role), t.tool, str(t.content)),
        )
        self._prune()
        return int(cur.lastrowid or 0)

    def recent(self, n: int | None = None) -> list[Turn]:
        limit = int(n) if n is not None else self.window
        rows = self._con.execute(
            "SELECT ts, role, tool, content FROM turns "
            "ORDER BY id DESC LIMIT ?",
            (max(0, limit),),
        ).fetchall()
        # rows come back newest-first; flip to chronological order.
        return [Turn(role=r[1], content=r[3], ts=r[0], tool=r[2])
                for r in reversed(rows)]

    def all(self) -> list[Turn]:
        rows = self._con.execute(
            "SELECT ts, role, tool, content FROM turns ORDER BY id ASC"
        ).fetchall()
        return [Turn(role=r[1], content=r[3], ts=r[0], tool=r[2]) for r in rows]

    def __len__(self) -> int:
        (n,) = self._con.execute("SELECT COUNT(*) FROM turns").fetchone()
        return int(n)

    def clear(self) -> None:
        self._con.execute("DELETE FROM turns")

    def close(self) -> None:
        if self._owns_con:
            try: self._con.close()
            except Exception: pass                          # noqa: BLE001

    # ---------- internals ----------

    def _prune(self) -> None:
        """Keep at most ``self.window`` rows; drop the oldest first."""
        self._con.execute(
            "DELETE FROM turns WHERE id IN ("
            "  SELECT id FROM turns ORDER BY id DESC LIMIT -1 OFFSET ?"
            ")",
            (self.window,),
        )
