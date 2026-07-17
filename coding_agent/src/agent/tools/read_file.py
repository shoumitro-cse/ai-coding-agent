"""tools/read_file.py — `ReadFileTool`."""
from __future__ import annotations

from pathlib import Path

from agent.tools.base import Tool, ToolResult


class ReadFileTool(Tool):
    name = "read_file"
    schema = {
        "type": "object",
        "properties": {
            "path":      {"type": "string"},
            "max_bytes": {"type": "integer", "default": 200_000},
        },
        "required": ["path"],
    }

    def __init__(self, repo_root: Path) -> None:
        self._root = Path(repo_root).resolve()

    def run(self, path: str, max_bytes: int = 200_000) -> ToolResult:
        p = (self._root / path).resolve()
        if self._root not in p.parents and p != self._root:
            return ToolResult(ok=False, error=f"path escapes repo root: {path}")
        if not p.is_file():
            return ToolResult(ok=False, error=f"not a file: {path}")
        data = p.read_bytes()[:max_bytes]
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            text = data.decode("utf-8", errors="replace")
        return ToolResult(ok=True, data={"path": path, "content": text, "bytes": len(data)})
