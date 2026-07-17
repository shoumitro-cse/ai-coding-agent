"""tools/write_file.py — `WriteFileTool`. Routes through SafetyGate then Approver."""
from __future__ import annotations

import difflib
from pathlib import Path
from typing import Callable

from agent.patch.apply import PatchApplier
from agent.review.approval import Approver
from agent.safety.gate import SafetyGate
from agent.tools.base import Tool, ToolResult


class WriteFileTool(Tool):
    name = "write_file"
    schema = {
        "type": "object",
        "description": (
            "Create or overwrite a file with the FULL new file body. "
            "Always pass BOTH `path` AND `content`. To patch an existing "
            "file with a unified diff, use the `apply_patch` tool instead."
        ),
        "properties": {
            "path":    {"type": "string", "description": "repo-relative file path"},
            "content": {"type": "string", "description": "the COMPLETE new file body (never empty, never a placeholder)"},
        },
        "required": ["path", "content"],
    }

    def __init__(
        self,
        applier:  PatchApplier,
        gate:     SafetyGate,
        approver: Approver | None = None,
        repo_root: Path | None = None,
        on_change: Callable[[list[str]], None] | None = None,
    ) -> None:
        self._applier = applier
        self._gate = gate
        self._approver = approver
        self._root = Path(repo_root) if repo_root else None
        self._on_change = on_change

    def run(self, path: str = "", content: str = "") -> ToolResult:
        if not path:
            return ToolResult(ok=False, error="missing `path`")
        if not content:
            return ToolResult(
                ok=False,
                error="missing `content`: write_file requires the FULL new file body.",
            )

        decision = self._gate.check_path(path)
        if not decision.allow:
            return ToolResult(ok=False, error=f"safety gate refused: {decision.reason}")

        if self._approver:
            preview = self._build_diff_preview(path, content)
            if not self._approver.approve(preview, summary=f"write {path}"):
                return ToolResult(ok=False, error="user rejected the change")

        res = self._applier.write_file(path, content)
        if res.ok and self._on_change is not None:
            try:
                self._on_change([path])
            except Exception:                              # noqa: BLE001 — indexer must never break writes
                pass
        return ToolResult(ok=res.ok, data={"touched": res.touched}, error=res.error)

    def _build_diff_preview(self, rel_path: str, new_content: str) -> str:
        old = ""
        if self._root is not None:
            target = self._root / rel_path
            if target.is_file():
                try:
                    old = target.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    old = ""
        return "".join(difflib.unified_diff(
            old.splitlines(keepends=True),
            new_content.splitlines(keepends=True),
            fromfile=f"a/{rel_path}",
            tofile=f"b/{rel_path}",
        )) or f"(new file: {rel_path}, {len(new_content)} bytes)\n"
