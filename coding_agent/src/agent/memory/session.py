"""memory/session.py — `SessionStore` + `SessionCheckpoint` (plan section 20).

Backs sessions with SQLite (WAL) at ``<root>/sessions.sqlite`` for the §20
``new_session`` / ``append_message`` / ``load`` / ``resume`` /
``list_sessions`` API. The legacy per-session JSON files (one
``<sid>.json`` under the ``root`` dir, with a free-form ``events`` list)
keep working — both backends live side-by-side so existing call sites
(:mod:`agent.cli`, ``smoke_di_wiring``, eval harness) are untouched.

Run-time state diagram (ASCII):

    Construction path — `SessionStore(root)`:

            SessionStore(root)
                         |
                         v
            +--------------------------+
            | _root = Path(root)       |
            | mkdir(parents=True)      |
            +------------+-------------+
                                     |
                                     v
            +--------------------------+      <root>/sessions.sqlite
            | sqlite3.connect(...)     |      isolation_level=None
            | PRAGMA journal_mode=WAL  |      check_same_thread=False
            +------------+-------------+
                                     |
                                     v
            +--------------------------+
            | _init_schema()           |
            |  sessions table          |
            |  messages table          |
            +------------+-------------+
                                     |
                                     v
                         ready for JSON + SQL APIs

    Legacy JSON-file path — `new()` / `append(sid, event_dict)` / `load()`:

            new()
                |
                v
            sid = uuid4()[:12]
                |
                +--> write <root>/<sid>.json = {"sid": sid, "events": []}
                |
                +--> mirror row in SQL sessions(status="running")
                |
                v
            return sid

            append(sid, event_dict)
                |
                +--> _append_json(): create/read JSON, append event, rewrite file
                |
                +--> _append_sql(): role = event.get("role", "event"),
                                                        content = json.dumps(event), insert message

            load(sid)
                |
                +--> if <sid>.json exists: return parsed JSON
                |
                +--> else synthesize {"sid", "events"} from SQL messages

    §20 SQLite path — `new_session()` / `append_message()` / `resume()`:

            new_session(task, repo=".")
                |
                +--> insert sessions row (repo, task, created, updated, running)
                |
                +--> also create legacy <sid>.json for load() compatibility
                |
                v
            return sid

            append(sid, role, content) / append_message(...)
                |
                +--> _append_sql():
                |      count current messages -> idx
                |      INSERT OR IGNORE session row if caller skipped new_session()
                |      INSERT message(session_id, idx, role, content, ts)
                |      UPDATE session.updated
                |
                +--> _append_json(): mirror role/content into legacy events

            load_messages(sid)
                |
                v
            SELECT role, content FROM messages ORDER BY idx
                |
                v
            return [{"role", "content"}, ...]

            resume(sid)
                |
                +--> SELECT session row
                |      missing row -> KeyError
                |
                +--> load_messages(sid)
                |
                v
            return SessionCheckpoint(...)

            finish(sid, status="done")
                |
                v
            UPDATE sessions SET status=?, updated=?

    Listing / shutdown:

            list_sessions(status=None)
                |
                +--> SELECT all sessions ORDER BY updated DESC
                |
                +--> if status given: WHERE status=?

            close()
                |
                v
            best-effort sqlite connection close

Optional / default-constructed collaborators:

    SessionStore constructor
        root        str | Path       required; directory auto-created

    Built internally
        _root       Path             session directory
        _db_path    Path             _root / "sessions.sqlite"
        _db         sqlite3.Connection  WAL-mode, autocommit-style connection

    SQLite schema
        sessions(id, repo, task, created, updated, status)
        messages(session_id, idx, role, content, ts)

    Legacy JSON mirror
        <root>/<sid>.json            {"sid": sid, "events": [...]}
                                                                    kept in sync for old callers

    SessionCheckpoint dataclass defaults
        messages      list[dict] = []
        tool_results  list[dict] = []
        created_at    float = 0.0
        updated_at    float = 0.0
        status        str = "running"

Important compatibility detail:
        `append()` is polymorphic. Use `append(sid, event_dict)` for the
        legacy event API, or `append(sid, role, content)` / `append_message()`
        for the §20 message API. Both forms mirror to both stores.
"""
from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4


# ---------------------------------------------------------------------------
# Dataclass
# ---------------------------------------------------------------------------
@dataclass
class SessionCheckpoint:
    id:           str
    repo:         str
    task:         str
    messages:     list[dict] = field(default_factory=list)
    tool_results: list[dict] = field(default_factory=list)
    created_at:   float = 0.0
    updated_at:   float = 0.0
    status:       str = "running"


# ---------------------------------------------------------------------------
# SessionStore
# ---------------------------------------------------------------------------
class SessionStore:
    """SQLite (WAL) + per-session JSON files.

    Legacy API (preserved):
      * ``store = SessionStore(root_dir)``
      * ``sid   = store.new()``
      * ``store.append(sid, event_dict)``  — 2-arg form
      * ``data  = store.load(sid)`` -> ``{"sid": ..., "events": [...]}``

    New §20 API:
      * ``sid   = store.new_session(task, repo=".")``
      * ``store.append(sid, role, content)`` — 3-arg form
      * ``msgs  = store.load_messages(sid)`` -> ``list[{"role","content"}]``
      * ``cp    = store.resume(sid)`` -> :class:`SessionCheckpoint`
      * ``store.list_sessions(status=None)`` -> ``list[dict]``
      * ``store.finish(sid, status)``
    """

    def __init__(self, root: str | Path) -> None:
        self._root = Path(root)
        self._root.mkdir(parents=True, exist_ok=True)
        
        # Main on-disk SQLite database for agent session metadata and messages.
        self._db_path = self._root / "sessions.sqlite"
        self._db = sqlite3.connect(str(self._db_path), isolation_level=None, check_same_thread=False)

        try:
            # WAL = Write-Ahead Logging (or Write-Ahead Log file).
            # SHM = Shared Memory (the shared-memory index/lock file used with WAL).
            # Enabling WAL creates/uses sidecar files:
            #   sessions.sqlite-wal and sessions.sqlite-shm.
            self._db.execute("PRAGMA journal_mode=WAL")
        except sqlite3.DatabaseError:
            pass

        self._init_schema()

    # ----- schema --------------------------------------------------------
    def _init_schema(self) -> None:
        self._db.executescript("""
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                repo TEXT NOT NULL,
                task TEXT NOT NULL,
                created REAL NOT NULL,
                updated REAL NOT NULL,
                status TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS messages (
                session_id TEXT NOT NULL,
                idx INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                ts REAL NOT NULL,
                PRIMARY KEY (session_id, idx)
            );
        """)

    # ----- legacy JSON-file API -----------------------------------------
    def new(self) -> str:
        sid = uuid4().hex[:12]
        (self._root / f"{sid}.json").write_text(json.dumps({"sid": sid, "events": []}))
        # Mirror in the SQL store so resume() can find it too.
        now = time.time()
        self._db.execute(
            "INSERT OR REPLACE INTO sessions VALUES (?,?,?,?,?,?)",
            (sid, str(self._root), "", now, now, "running"),
        )
        return sid

    def load(self, sid: str) -> dict:
        f = self._root / f"{sid}.json"
        if f.exists():
            return json.loads(f.read_text())
        # Synthesize from SQL when no JSON file exists.
        return {"sid": sid, "events": [{"role": r, "content": c} for r, c in self._fetch_messages(sid)]}

    # ----- §20 new_session API ------------------------------------------
    def new_session(self, task: str, repo: str | None = None) -> str:
        sid = uuid4().hex[:12]
        now = time.time()
        self._db.execute(
            "INSERT INTO sessions VALUES (?,?,?,?,?,?)",
            (sid, repo or str(self._root), task, now, now, "running"),
        )
        # Also drop a JSON file so legacy ``load()`` still works.
        (self._root / f"{sid}.json").write_text(
            json.dumps({"sid": sid, "events": []}))
        return sid

    # ----- polymorphic append -------------------------------------------
    def append(self, sid: str, *args: Any) -> None:
        """Two forms:

        * ``append(sid, event_dict)`` — legacy
        * ``append(sid, role, content)`` — §20
        """
        if len(args) == 1 and isinstance(args[0], dict):
            event = args[0]
            self._append_json(sid, event)
            role = str(event.get("role", "event"))
            content = json.dumps(event, default=str)
            self._append_sql(sid, role, content)
        elif len(args) == 2:
            role, content = str(args[0]), str(args[1])
            self._append_sql(sid, role, content)
            self._append_json(sid, {"role": role, "content": content})
        else:
            raise TypeError(
                "append() takes (sid, event_dict) or (sid, role, content)")

    def append_message(self, sid: str, role: str, content: str) -> None:
        self.append(sid, role, content)

    # ----- §20 readers --------------------------------------------------
    def load_messages(self, sid: str) -> list[dict]:
        return [{"role": r, "content": c} for r, c in self._fetch_messages(sid)]

    def resume(self, sid: str) -> SessionCheckpoint:
        row = self._db.execute(
            "SELECT id, repo, task, created, updated, status "
            "FROM sessions WHERE id=?", (sid,),
        ).fetchone()
        if not row:
            raise KeyError(f"unknown session {sid!r}")
        sid2, repo, task, created, updated, status = row
        return SessionCheckpoint(
            id=sid2, repo=repo, task=task,
            messages=self.load_messages(sid),
            tool_results=[], created_at=created,
            updated_at=updated, status=status,
        )

    def list_sessions(self, status: str | None = None) -> list[dict]:
        if status is None:
            rows = self._db.execute(
                "SELECT id, repo, task, created, updated, status "
                "FROM sessions ORDER BY updated DESC").fetchall()
        else:
            rows = self._db.execute(
                "SELECT id, repo, task, created, updated, status "
                "FROM sessions WHERE status=? ORDER BY updated DESC",
                (status,)).fetchall()
        return [{"id": r[0], "repo": r[1], "task": r[2], "created": r[3], "updated": r[4], "status": r[5]} for r in rows]

    def finish(self, sid: str, status: str = "done") -> None:
        self._db.execute(
            "UPDATE sessions SET status=?, updated=? WHERE id=?",
            (status, time.time(), sid),
        )

    # ----- internals -----------------------------------------------------
    def _append_json(self, sid: str, event: dict) -> None:
        f = self._root / f"{sid}.json"
        if not f.exists():
            f.write_text(json.dumps({"sid": sid, "events": []}))
        data = json.loads(f.read_text())
        data.setdefault("events", []).append(event)
        f.write_text(json.dumps(data, default=str))

    def _append_sql(self, sid: str, role: str, content: str) -> None:
        n = self._db.execute(
            "SELECT COUNT(*) FROM messages WHERE session_id=?", (sid,),
        ).fetchone()[0]
        # Auto-create a session row if the caller skipped new_session().
        self._db.execute(
            "INSERT OR IGNORE INTO sessions VALUES (?,?,?,?,?,?)",
            (sid, str(self._root), "", time.time(), time.time(), "running"),
        )
        self._db.execute(
            "INSERT INTO messages VALUES (?,?,?,?,?)",
            (sid, n, role, content, time.time()),
        )
        self._db.execute(
            "UPDATE sessions SET updated=? WHERE id=?",
            (time.time(), sid),
        )

    def _fetch_messages(self, sid: str) -> list[tuple[str, str]]:
        return self._db.execute(
            "SELECT role, content FROM messages WHERE session_id=? ORDER BY idx",
            (sid,),
        ).fetchall()

    def close(self) -> None:
        try:
            self._db.close()
        except Exception:
            pass


__all__ = ["SessionStore", "SessionCheckpoint"]
