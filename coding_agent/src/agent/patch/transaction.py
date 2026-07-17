"""patch/transaction.py — `EditTransaction` git-stash rollback context manager (plan §4.7)."""
from __future__ import annotations

import subprocess
import uuid


class EditTransaction:
    """Context manager: on exit-without-commit, restore the working tree from
    a `git stash --include-untracked` snapshot taken at __enter__."""

    def __init__(self, repo: str, *, label: str = "") -> None:
        self.repo  = repo
        self.label = label or f"agent-tx-{uuid.uuid4().hex[:8]}"
        self.stash_ref: str | None = None
        self.committed = False
        self._git_ok   = True

    @staticmethod
    def _run(cmd: list[str], cwd: str) -> subprocess.CompletedProcess:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)

    def __enter__(self) -> "EditTransaction":
        # If repo isn't a git repo, degrade to a no-op transaction.
        check = self._run(["git", "rev-parse", "--is-inside-work-tree"], cwd=self.repo)
        if check.returncode != 0:
            self._git_ok = False
            return self
        r = self._run(["git", "stash", "push", "--include-untracked",
                       "--keep-index", "-m", self.label], cwd=self.repo)
        if r.returncode == 0 and "No local changes to save" not in r.stdout:
            self.stash_ref = self.label
        return self

    def commit(self) -> None:
        if self._git_ok and self.stash_ref:
            self._run(["git", "stash", "drop", "stash@{0}"], cwd=self.repo)
            self.stash_ref = None
        self.committed = True

    def rollback(self) -> None:
        if not self._git_ok:
            return
        self._run(["git", "checkout", "--", "."], cwd=self.repo)
        self._run(["git", "clean", "-fd"], cwd=self.repo)
        if self.stash_ref:
            self._run(["git", "stash", "pop", "stash@{0}"], cwd=self.repo)
            self.stash_ref = None

    def __exit__(self, exc_type, exc, tb) -> bool:
        if self.committed:
            return False
        try:
            self.rollback()
        except Exception:
            try: self._run(["git", "reset", "--hard"], cwd=self.repo)
            except Exception: pass
        return False     # never swallow exceptions
