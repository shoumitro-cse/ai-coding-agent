"""patch/unified_diff_apply.py — `UnifiedDiffApplier` strict→3way→reject (plan §4.8.2)."""
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path


class UnifiedDiffApplier:
    def __init__(self, repo: Path) -> None:
        self.repo = repo

    @staticmethod
    def _run(cmd: list[str], cwd: str) -> subprocess.CompletedProcess:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)

    def run(self, patch_text: str) -> dict:
        repo_p = self.repo
        repo = str(repo_p)
        for stale in repo_p.rglob("*.rej"):
            try: stale.unlink()
            except OSError: pass

        with tempfile.NamedTemporaryFile("w", suffix=".patch", delete=False,
                                         encoding="utf-8") as f:
            f.write(patch_text)
            patch_file = f.name
        try:
            chk = UnifiedDiffApplier._run(
                ["git", "apply", "--check", patch_file], cwd=repo)
            if chk.returncode == 0:
                ap = UnifiedDiffApplier._run(
                    ["git", "apply", "--recount", "--whitespace=nowarn", patch_file],
                    cwd=repo)
                if ap.returncode == 0:
                    return {"ok": True, "mode": "strict"}

            ap3 = UnifiedDiffApplier._run(
                ["git", "apply", "--3way", "--recount", patch_file], cwd=repo)
            if ap3.returncode == 0:
                return {"ok": True, "mode": "3way"}

            apr = UnifiedDiffApplier._run(
                ["git", "apply", "--reject", "--recount", patch_file], cwd=repo)
            rejs = sorted(str(p.relative_to(repo_p))
                          for p in repo_p.rglob("*.rej"))
            return {
                "ok":      apr.returncode == 0 and not rejs,
                "mode":    "reject",
                "rejects": rejs,
                "stderr":  apr.stderr.strip(),
            }
        finally:
            try: os.unlink(patch_file)
            except OSError: pass
