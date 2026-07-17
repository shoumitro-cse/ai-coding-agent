"""tools/search.py — `SearchTool` (ripgrep wrapper, falls back to stdlib walk)."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from agent.tools.base import Tool, ToolResult


class SearchTool(Tool):
    name = "search"
    schema = {
        "type": "object",
        "properties": {
            "pattern":     {"type": "string"},
            "glob":        {"type": "string", "default": ""},
            "max_matches": {"type": "integer", "default": 200},
        },
        "required": ["pattern"],
    }

    # Directories that are agent state, VCS, virtualenvs, build/cache, or
    # vendored deps. Hits inside these are noise and feed back into the
    # next prompt as bloat. Override behaviour by using a `glob` that
    # explicitly targets one of these paths.
    _EXCLUDE_DIRS = (
        ".agent", ".git", ".hg", ".svn",
        ".venv", "venv", "env", "__pycache__",
        "node_modules", ".tox", ".mypy_cache", ".pytest_cache",
        ".ruff_cache", ".idea", ".vscode",
        "dist", "build", ".next", ".cache",
    )

    def __init__(self, repo_root: Path) -> None:
        self._root = Path(repo_root).resolve()
        self._rg = shutil.which("rg")

    def run(self, pattern: str, glob: str = "", max_matches: int = 200) -> ToolResult:
        if self._rg:
            return self._rg_search(pattern, glob, max_matches)
        return self._py_fallback(pattern, glob, max_matches)

    def _rg_search(self, pattern: str, glob: str, n: int) -> ToolResult:
        cmd = [self._rg, "--no-heading", "--with-filename", "--line-number",
               "--max-count", str(n), pattern]
        if glob:
            cmd += ["-g", glob]
        # Always exclude noise dirs unless the caller's glob explicitly
        # targets one of them.
        for d in self._EXCLUDE_DIRS:
            if not glob or d not in glob:
                cmd += ["-g", f"!{d}", "-g", f"!**/{d}/**"]
        try:
            r = subprocess.run(cmd, cwd=self._root, capture_output=True, text=True, timeout=20)
        except subprocess.TimeoutExpired:
            return ToolResult(ok=False, error="ripgrep timed out (20s)")
        hits = [l for l in r.stdout.splitlines() if l][:n]
        return ToolResult(ok=True, data={"hits": hits, "count": len(hits)})

    def _py_fallback(self, pattern: str, glob: str, n: int) -> ToolResult:
        import re
        rx = re.compile(pattern)
        out: list[str] = []
        excl = self._EXCLUDE_DIRS
        for p in self._root.rglob(glob or "*"):
            if not p.is_file():
                continue
            # Skip files whose path crosses an excluded directory
            # (unless the caller explicitly globbed into one).
            try:
                rel_parts = p.relative_to(self._root).parts
            except ValueError:
                rel_parts = p.parts
            if any(part in excl for part in rel_parts[:-1]) and not (
                glob and any(d in glob for d in excl)
            ):
                continue
            try:
                for i, line in enumerate(p.read_text(errors="replace").splitlines(), 1):
                    if rx.search(line):
                        out.append(f"{p.relative_to(self._root)}:{i}:{line}")
                        if len(out) >= n:
                            return ToolResult(ok=True, data={"hits": out, "count": len(out)})
            except (OSError, UnicodeDecodeError):
                continue
        return ToolResult(ok=True, data={"hits": out, "count": len(out)})
