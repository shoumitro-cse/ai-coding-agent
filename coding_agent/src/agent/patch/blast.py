"""patch/blast.py — `BlastRadius` impact summary (plan §4.18)."""
from __future__ import annotations

import subprocess
from pathlib import Path


class BlastRadius:
    def __init__(self, repo: Path) -> None:
        self.repo = repo

    @staticmethod
    def _run(cmd: list[str], cwd: str) -> subprocess.CompletedProcess:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)

    def of(self, before_head: str | None = None) -> dict:
        base = before_head or "HEAD"
        out = BlastRadius._run(["git", "--no-pager", "diff", "--shortstat", base],
                               cwd=str(self.repo))
        files = added = removed = 0
        if out.stdout:
            for tok in out.stdout.split(","):
                tok = tok.strip()
                if not tok:
                    continue
                head = tok.split()[0]
                try:
                    n = int(head)
                except ValueError:
                    continue
                if "file"      in tok: files   = n
                if "insertion" in tok: added   = n
                if "deletion"  in tok: removed = n
        name_only = BlastRadius._run(
            ["git", "--no-pager", "diff", "--name-only", base],
            cwd=str(self.repo)).stdout.split()
        return {"files_changed": files, "lines_added": added,
                "lines_removed": removed, "paths": name_only}
