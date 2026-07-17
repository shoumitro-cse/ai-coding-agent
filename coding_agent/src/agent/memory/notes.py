"""memory/notes.py — `NotesStore`. Skeleton; SQLite-backed long-term notes."""
from __future__ import annotations

import sqlite3
from pathlib import Path


class NotesStore:
    _DDL = """CREATE TABLE IF NOT EXISTS notes (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts TEXT DEFAULT CURRENT_TIMESTAMP,
        topic TEXT, body TEXT)"""

    def __init__(self, path: Path) -> None:
        self._path = Path(path); self._path.parent.mkdir(parents=True, exist_ok=True)
        self._con = sqlite3.connect(self._path)
        self._con.execute("PRAGMA journal_mode=WAL")
        self._con.execute(self._DDL); self._con.commit()

    def add(self, topic: str, body: str) -> int:
        cur = self._con.execute("INSERT INTO notes(topic, body) VALUES (?, ?)", (topic, body))
        self._con.commit(); return cur.lastrowid or 0

    def by_topic(self, topic: str) -> list[tuple[int, str, str, str]]:
        return self._con.execute(
            "SELECT id, ts, topic, body FROM notes WHERE topic = ? ORDER BY id DESC", (topic,)
        ).fetchall()
