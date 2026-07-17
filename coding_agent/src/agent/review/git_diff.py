"""review/git_diff.py — `GitDiff` (plan §7.1).

Thin, side-effect-free wrapper around the `git diff` CLI for working-tree
and staged diffs. Always passes ``--no-color`` so the renderer owns ANSI.
"""
from __future__ import annotations

import subprocess
from pathlib import Path


class GitDiff:
    """Run `git diff` against a working tree."""

    def __init__(self, repo: str | Path) -> None:
        self.repo = Path(repo)

    # -- public --------------------------------------------------------

    def working_tree(self, paths: list[str] | None = None,
                     timeout: float = 15.0) -> str:
        cmd = ["git", "diff", "--no-color"]
        if paths:
            cmd.append("--")
            cmd.extend(paths)
        return self._run(cmd, timeout=timeout)

    def staged(self, timeout: float = 15.0) -> str:
        return self._run(["git", "diff", "--cached", "--no-color"],
                         timeout=timeout)

    def changed_files(self, timeout: float = 15.0) -> list[str]:
        out = self._run(["git", "status", "--porcelain"], timeout=timeout)
        files: list[str] = []
        for line in out.splitlines():
            if len(line) < 4:
                continue
            path = line[3:].strip()
            if " -> " in path:                     # rename: "old -> new"
                path = path.split(" -> ", 1)[1]
            files.append(path)
        return files

    # -- internal ------------------------------------------------------

    def _run(self, cmd: list[str], *, timeout: float) -> str:
        try:
            r = subprocess.run(
                cmd, cwd=self.repo, capture_output=True, text=True,
                timeout=timeout,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return ""
        return r.stdout or ""
