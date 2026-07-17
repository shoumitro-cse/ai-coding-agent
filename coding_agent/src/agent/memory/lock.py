"""memory/lock.py — `RepoLock` (plan section 20).

File-based mutual-exclusion lock preventing concurrent agent processes
from editing the same repository.  Guards against lost writes, SQLite
corruption (sessions/cache/embeddings), and contradictory patches.

Opt-in via ``--lock``; released in ``CLI._shutdown()``.
Lock file: ``<state_dir>/repo.lock``.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import IO

try:
    import fcntl  # type: ignore
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore


class RepoLock:
    """File-based lock used as a context manager.

    * ``RepoLock(path)`` — path may be a file (legacy) or a directory.
      When it's a directory we lock ``<dir>/.agent/agent.lock``.
    * ``with RepoLock(path) as lock:`` — blocks up to ``timeout`` seconds.
    * ``lock.acquire()`` / ``lock.release()`` — legacy explicit form.
    """

    def __init__(self, path: str | Path, *, timeout: float = 30.0,
                 poll_interval: float = 0.1) -> None:
        p = Path(path)
        if p.is_dir():
            p = p / ".agent" / "agent.lock"
        self._path = p
        self._timeout = float(timeout)
        self._poll = float(poll_interval)
        self._fp: IO | None = None
        self._held = False

    @property
    def path(self) -> Path:
        return self._path

    @property
    def held(self) -> bool:
        return self._held

    # ----- legacy explicit API ------------------------------------------
    def acquire(self) -> bool:
        """Legacy non-blocking acquire. Returns ``True`` on success."""
        if self._held:
            return True
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(self._path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            self._held = True
            return True
        except FileExistsError:
            return False

    def release(self) -> None:
        if self._fp is not None:
            try:
                if fcntl is not None:
                    fcntl.flock(self._fp, fcntl.LOCK_UN)
            finally:
                try:
                    self._fp.close()
                except Exception:
                    pass
                self._fp = None
        try:
            self._path.unlink()
        except FileNotFoundError:
            pass
        self._held = False

    # ----- §20 context-manager API --------------------------------------
    def __enter__(self) -> "RepoLock":
        deadline = time.monotonic() + self._timeout
        # Poll the legacy PID-file lock; flock-style timeout semantics.
        while True:
            if self.acquire():
                return self
            if time.monotonic() > deadline:
                raise TimeoutError(f"another agent holds {self._path}")
            time.sleep(self._poll)

    def __exit__(self, *exc_info) -> None:
        self.release()


__all__ = ["RepoLock"]
