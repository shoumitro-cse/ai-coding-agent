"""tools/git_ops.py — `GitOpsTool` (plan §7).

Allow-listed wrapper around the ``git`` CLI used by the agent for diff /
stash / commit workflows.  Dangerous subcommands (push, reset, clean,
rebase, …) are rejected up-front; everything is read-only or local.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

from agent.tools.base import Tool, ToolResult


class GitOpsTool(Tool):
    """Tool wrapper around `git diff` / `stash` / `commit`."""

    name = "git"
    schema = {
        "type": "object",
        "properties": {"args": {"type": "array",
                                 "items": {"type": "string"}}},
        "required": ["args"],
    }
    # Subcommands the agent may run.  Anything not listed is rejected.
    _SAFE = frozenset({
        "status", "diff", "log", "show", "rev-parse", "branch", "ls-files",
        "stash", "add", "commit", "checkout", "restore",
    })
    # Within an allowed subcommand, these flags are still rejected to
    # avoid foot-guns — `--force`, network ops, history rewrites, etc.
    _DENY_FLAGS = frozenset({
        "--force", "-f", "--hard", "--mixed", "--soft",
        "--exec", "--upload-pack", "--receive-pack",
    })

    def __init__(self, repo_root: Path, *, timeout: float = 15.0) -> None:
        self._root = Path(repo_root)
        self._timeout = float(timeout)

    # -- Tool plumbing -------------------------------------------------

    def run(self, args: list[str]) -> ToolResult:
        if not args:
            return ToolResult(ok=False, error="git: missing subcommand")
        sub = args[0]
        if sub not in self._SAFE:
            return ToolResult(
                ok=False,
                error=f"git subcommand not in allow-list: {sub}")
        bad = [a for a in args[1:] if a in self._DENY_FLAGS]
        if bad:
            return ToolResult(
                ok=False, error=f"git: rejected flags {bad}")
        return self._exec(["git", *args])

    # -- Convenience wrappers (used by DiffViewer / Approver) ---------

    def diff(self, *, staged: bool = False,
             paths: list[str] | None = None) -> ToolResult:
        cmd = ["git", "diff", "--no-color"]
        if staged:
            cmd.append("--cached")
        if paths:
            cmd.append("--")
            cmd.extend(paths)
        return self._exec(cmd)

    def stash(self, message: str | None = None) -> ToolResult:
        cmd = ["git", "stash", "push"]
        if message:
            cmd.extend(["-m", message])
        return self._exec(cmd)

    def commit(self, message: str, *,
               paths: list[str] | None = None) -> ToolResult:
        if paths:
            add = self._exec(["git", "add", "--", *paths])
            if not add.ok:
                return add
        return self._exec(["git", "commit", "-m", message])

    # -- internal ------------------------------------------------------

    def _exec(self, cmd: list[str]) -> ToolResult:
        try:
            r = subprocess.run(cmd, cwd=self._root,
                               capture_output=True, text=True,
                               timeout=self._timeout)
        except FileNotFoundError:
            return ToolResult(ok=False, error="git binary not found")
        except subprocess.TimeoutExpired:
            return ToolResult(ok=False,
                              error=f"git timed out after {self._timeout}s")
        return ToolResult(
            ok=r.returncode == 0,
            data={"stdout": r.stdout, "stderr": r.stderr},
            error=None if r.returncode == 0 else f"exit {r.returncode}",
        )
