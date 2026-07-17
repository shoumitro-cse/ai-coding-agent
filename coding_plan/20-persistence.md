# 20. Persistence & concurrency → resume across restart, lock the repo

> **Class contract** (see [README → OOP requirements](README.md#oop-requirements))
>
> | File | Class | Notes |
> |---|---|---|
> | `memory/session.py` | `SessionStore` | save/load/resume to `.agent/sessions/<id>.json` |
> | `memory/lock.py` | `RepoLock` | `flock` on the repo — context manager |
>
> `CLI.run()` uses `with self._lock:` around the loop; `AgentLoop`
> checkpoints via `SessionStore` after each turn.

[Section 6](06-memory-context.md) keeps `AgentMemory` in RAM. Crash
the process, lose the conversation. Two agents on the same repo? Race
conditions on `git apply`. Both are easy to fix.

> Related: [6. Memory / context](06-memory-context.md), [7. Git diff review](07-git-diff-review.md), [14. Telemetry & cost](14-telemetry.md)

## 20.1 Persist conversations to SQLite

```python
import sqlite3, json, time, uuid
from pathlib import Path

class SessionStore:
    def __init__(self, path: str = ".agent/sessions.db"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, isolation_level=None)  # autocommit
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY, repo TEXT, task TEXT,
                created REAL, updated REAL, status TEXT
            )""")
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                session_id TEXT, idx INTEGER, role TEXT, content TEXT,
                PRIMARY KEY (session_id, idx)
            )""")

    def new_session(self, repo: str, task: str) -> str:
        sid = uuid.uuid4().hex
        now = time.time()
        self.db.execute(
            "INSERT INTO sessions VALUES (?,?,?,?,?,?)",
            (sid, repo, task, now, now, "running"),
        )
        return sid

    def append(self, sid: str, role: str, content: str):
        n = self.db.execute(
            "SELECT COUNT(*) FROM messages WHERE session_id=?", (sid,)
        ).fetchone()[0]
        self.db.execute(
            "INSERT INTO messages VALUES (?,?,?,?)", (sid, n, role, content)
        )
        self.db.execute(
            "UPDATE sessions SET updated=?, status='running' WHERE id=?",
            (time.time(), sid),
        )

    def load(self, sid: str) -> list[dict]:
        rows = self.db.execute(
            "SELECT role, content FROM messages WHERE session_id=? ORDER BY idx",
            (sid,),
        ).fetchall()
        return [{"role": r, "content": c} for r, c in rows]

    def finish(self, sid: str, status: str):
        self.db.execute("UPDATE sessions SET status=? WHERE id=?", (status, sid))
```

Wire into `AgentMemory` (the §06 conversation-memory class — shown
here as the consumer of `SessionStore`, **not** a §20 class):

```python
class AgentMemory:                                  # defined in §06; wiring example only
    def __init__(self, store: SessionStore, sid: str | None = None):
        self.store = store
        self.sid = sid or store.new_session(repo=..., task=...)
        self.messages = store.load(self.sid)

    def add_message(self, role: str, content: str):
        self.messages.append({"role": role, "content": content})
        self.store.append(self.sid, role, content)
```

## 20.2 Per-repo lock file

Two `agent_loop` runs on the same repo will fight over the working
tree. Use a flock-style lock.

```python
import fcntl, contextlib

class RepoLock:
    def __init__(self, repo_path: str, timeout: float = 30.0):
        self.repo_path, self.timeout = repo_path, timeout
        self._fp = None

    @contextlib.contextmanager
    def acquire(self):
        lock_file = Path(self.repo_path) / ".agent" / "repo.lock"
        lock_file.parent.mkdir(parents=True, exist_ok=True)
        self._fp = open(lock_file, "w")
        deadline = time.time() + self.timeout
        while True:
            try:
                fcntl.flock(self._fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.time() > deadline:
                    raise TimeoutError(f"another agent holds {lock_file}")
                time.sleep(0.5)
        try:
            yield
        finally:
            fcntl.flock(self._fp, fcntl.LOCK_UN)
            self._fp.close()
```

Use it (inside an `AgentLoop.run()` method):

```python
class AgentLoop:
    def run(self, user_task, repo_path, ...):
        with RepoLock(repo_path).acquire():
            # everything from the existing agent_loop body
            ...
```

## 20.3 Worktrees for parallel agents

If you actually want N agents on one repo, give each a `git worktree`
so they edit isolated working trees backed by the same `.git`:

```bash
git worktree add ../repo-agent-1 HEAD
git worktree add ../repo-agent-2 HEAD
```

Each agent then runs in its own directory; merge results into `main`
after review.

## 20.4 Resume CLI

```python
class ResumeCommand:
    def __init__(self, store: SessionStore, agent_loop):
        self.store, self._agent_loop = store, agent_loop

    def run(self, sid: str):
        rows = self.store.db.execute(
            "SELECT repo, task FROM sessions WHERE id=?", (sid,)
        ).fetchone()
        if not rows:
            raise SystemExit(f"unknown session {sid}")
        repo, task = rows
        return self._agent_loop(task, repo, session_id=sid)
```

## 20.5 Pitfalls

```text
- SQLite without WAL                → readers block writers; always WAL mode
- flock on NFS                       → unreliable; use a real lock service
- Stale lock after crash             → `flock` releases on fd close, but a
                                       hung process holds it; add a TTL check
- Resuming with a stale repo state   → on resume, run `git status`; if the
                                       working tree changed, refuse or rebuild
                                       memory
- Persisting raw secrets             → SessionStore is on disk; pipe content
                                       through redact() (12) before append()
- Two worktrees, one venv            → activate per-worktree environments,
                                       or you'll share package state
```

## Coding steps (class-based reference implementation)

**Default = free / offline:** SQLite (WAL mode) at
`.agent/sessions.sqlite` + filesystem checkpoints. No daemon, no
network, no API key. Paid swap = Postgres / Redis / S3 backends.

Persistence is **three cooperating classes** behind a single
`SessionStore(repo).resume(sid)` entry point.

### Step 0 — dataclass

```python
@dataclass
class SessionCheckpoint:
    """Conversation + repo state snapshot."""
    id:          str
    repo:        str
    task:        str
    messages:    list[dict]
    tool_results: list[dict]
    created_at:  float
    updated_at:  float
```

### Step 1 — `RepoLock`

```python
class RepoLock:
    """flock(LOCK_EX) on `.agent/agent.lock`; use as a context manager.
    Prevents two CLI invocations from racing on the same repo."""
    def __init__(self, repo: str):
        self.path = Path(repo) / ".agent" / "agent.lock"
    def __enter__(self): ...
    def __exit__(self, *a): ...
```

### Step 2 — `SessionStore`

```python
class SessionStore:
    """Save/load conversations; resume via session ID. SQLite WAL."""
    def __init__(self, repo: str = "."):
        self.repo = Path(repo).resolve()
        self.db   = sqlite3.connect(self.repo / ".agent" / "sessions.sqlite")
        self.db.execute("PRAGMA journal_mode=WAL")
        self._init_schema()
    def new_session(self, task: str) -> str: ...
    def append(self, sid: str, role: str, content: str) -> None: ...
    def load(self, sid: str) -> list[dict]: ...
    def resume(self, sid: str) -> SessionCheckpoint: ...
    def list_sessions(self, status: str | None = None) -> list[dict]: ...
```

### Step 3 — wire it up

```python
# inside CLI.run()  (per README §Final composition)
with RepoLock(self._cfg.repo_root):
    store = SessionStore(self._cfg.repo_root)
    sid   = self._cfg.session_id or store.new_session(task)
    history = store.load(sid)
    # … agent loop appends each turn via store.append(sid, role, content)
```

### Class-responsibility cheatsheet

| Class               | Owns                                | Swap when                  |
|---------------------|-------------------------------------|----------------------------|
| `SessionCheckpoint` | Serialised session shape            | Change wire format         |
| `RepoLock`          | Cross-process exclusion             | Distributed coordination   |
| `SessionStore`      | SQLite schema + read/append/resume  | Postgres / Redis / S3      |

### Class diagram

```text
        ┌──────────────────┐
        │   SessionStore     │  ── persistence facade
        └─┬────────┬───────┘
          │        │
          ▼        ▼
      ┌───────┐  ┌──────────┐
      │SQLite │  │ RepoLock │
      │(WAL)  │  │ (flock)  │
      └───────┘  └──────────┘

  Legend:  ◇── owns
```

