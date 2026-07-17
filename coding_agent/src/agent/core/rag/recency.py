"""core/rag/recency.py — :class:`RecencyBoost` via ``git log`` (plan §2.13).

Ranks files the user (or her team) edited recently above older-but-
similar matches. Implementation walks ``git log --name-only`` once,
caches the resulting ``path → unix-ts`` map, and applies an
exponential decay bump to ``Hit.final_score``.

Edge cases:
- Not a git repo / git binary missing → no-op.
- Hit.path doesn't appear in the log → no boost.
- Cache is invalidated when ``HEAD`` moves (cheap shell call).
"""
from __future__ import annotations

import math
import shutil
import subprocess
import threading
import time
from pathlib import Path

from .types import Hit


class RecencyBoost:
    """Cache-the-walk-once class: one ``git log`` per HEAD per process.

    Flow (called from pipeline stage 6)::

        run(hits)
          │
          ├─ 1. _refresh() — shell out to `git log --name-only --since=N`
          │     builds {path → unix_timestamp} map; cached per HEAD
          │     (re-runs only when HEAD moves)
          │
          ├─ 2. For each hit, look up its path in the git-mtime map:
          │     bump = max_boost × e^(−decay × age_seconds)
          │     hit.final_score += bump
          │
          └─ 3. Re-sort hits by final_score descending

    Example: half_life_days=7, max_boost=0.15
      file edited 1 day ago  → bump ≈ 0.14  (almost full boost)
      file edited 14 days ago → bump ≈ 0.04  (fading)
      file edited 60 days ago → bump ≈ 0.00  (negligible)
      file not in git log     → no change

    Graceful: not a git repo / git missing → disables itself (no-op).
    """

    def __init__(
        self,
        repo: str | Path = ".",
        *,
        half_life_days: float = 7.0,
        max_boost: float = 0.15,
        enabled: bool = True,
    ) -> None:
        self.repo = str(repo)
        self.half_life_days = half_life_days
        self.max_boost = max_boost
        self.enabled = enabled
        self._cache: dict[str, int] = {}
        self._head: str = ""
        self._lock = threading.Lock()

    # ---------- public ----------

    def run(self, hits: list[Hit]) -> list[Hit]:
        if not self.enabled or not hits:
            return hits
        recent = self._refresh()
        if not recent:
            # Non-git repo or empty git log: stop shelling out for every
            # subsequent query in this process.
            self.enabled = False
            return hits
        now = time.time()
        decay = math.log(2) / max(self.half_life_days * 86_400, 1.0)
        for h in hits:
            ts = recent.get(h.path)
            if ts is None:
                continue
            age = max(now - ts, 0)
            bump = self.max_boost * math.exp(-decay * age)
            base = h.final_score or h.rerank_score or h.rrf_score or h.score or 1.0
            h.final_score = base + bump
            if not h.mtime_ns:
                h.mtime_ns = int(ts * 1e9)
        hits.sort(key=lambda h: -h.final_score)
        return hits

    # ---------- internals ----------

    def _refresh(self) -> dict[str, int]:
        head = self._git(self.repo, ["rev-parse", "HEAD"]).strip()
        with self._lock:
            if self._cache and head == self._head:
                return self._cache
            self._cache = self.git_recent_files(
                self.repo, since_days=int(self.half_life_days * 8),
            )
            self._head = head
            return self._cache

    @staticmethod
    def _git(repo: str | Path, args: list[str], *, timeout: int = 5) -> str:
        if not shutil.which("git"):
            return ""
        try:
            proc = subprocess.run(
                ["git", *args], cwd=str(repo),
                capture_output=True, text=True, timeout=timeout,
            )
        except (subprocess.TimeoutExpired, OSError):
            return ""
        return proc.stdout or ""

    @classmethod
    def git_recent_files(cls, repo: str | Path, *,
                         since_days: int = 30) -> dict[str, int]:
        """Return ``path → unix-ts`` of the most recent commit touching it."""
        out = cls._git(
            repo,
            ["log", f"--since={since_days}.days.ago", "--name-only",
             "--pretty=format:%ct"],
        )
        last: dict[str, int] = {}
        cur_ts = 0
        for line in out.splitlines():
            line = line.strip()
            if not line:
                continue
            if line.isdigit():
                cur_ts = int(line)
            elif cur_ts and line not in last:                # git log is reverse-chrono
                last[line] = cur_ts
        return last
