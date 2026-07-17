"""patch/formatters.py — `Formatter` format-on-save coop (§4.14) + hook detection (§4.17)."""
from __future__ import annotations

import subprocess
from pathlib import Path


class Formatter:
    """Run the project's formatter for each touched file (best-effort)."""

    FORMATTERS_BY_EXT: dict[str, list[str]] = {
        ".py":  ["ruff", "format"],
        ".js":  ["prettier", "--write"],
        ".jsx": ["prettier", "--write"],
        ".ts":  ["prettier", "--write"],
        ".tsx": ["prettier", "--write"],
        ".go":  ["gofmt", "-w"],
        ".rs":  ["rustfmt"],
    }

    def __init__(self, repo: Path, *, enabled: bool = True) -> None:
        self.repo = repo
        self.enabled = enabled

    def run(self, touched: list[str]) -> dict[str, int]:
        if not self.enabled or not touched:
            return {}
        by_ext: dict[str, list[str]] = {}
        for t in touched:
            ext = Path(t).suffix
            if ext in Formatter.FORMATTERS_BY_EXT:
                by_ext.setdefault(ext, []).append(t)
        out: dict[str, int] = {}
        for ext, files in by_ext.items():
            cmd = [*Formatter.FORMATTERS_BY_EXT[ext], *files]
            try:
                r = subprocess.run(cmd, cwd=str(self.repo),
                                   capture_output=True, text=True, timeout=60)
                out[ext] = r.returncode
            except (FileNotFoundError, subprocess.TimeoutExpired):
                out[ext] = -1
        return out

    @staticmethod
    def detect_hooks(repo: Path) -> list[str]:
        out: list[str] = []
        if (repo / ".husky").is_dir():                          out.append("husky")
        if (repo / ".pre-commit-config.yaml").exists():         out.append("pre-commit")
        if (repo / "lefthook.yml").exists() \
                or (repo / "lefthook.yaml").exists():           out.append("lefthook")
        if (repo / ".git" / "hooks" / "pre-commit").exists():   out.append("git-pre-commit")
        return out
