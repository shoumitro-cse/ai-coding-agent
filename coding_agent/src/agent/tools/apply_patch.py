"""tools/apply_patch.py \u2014 `ApplyPatchTool`. Routes unified diffs through Approver + PatchApplier."""
from __future__ import annotations

from typing import Callable

from agent.patch.apply import PatchApplier
from agent.review.approval import Approver
from agent.tools.base import Tool, ToolResult


class ApplyPatchTool(Tool):
    name = "apply_patch"
    schema = {
        "type": "object",
        "description": (
            "Apply a unified diff to the repo (multi-file patches supported). "
            "Use this for surgical edits to existing files; use `write_file` to "
            "create a new file or fully overwrite an existing one."
        ),
        "properties": {
            "diff": {
                "type": "string",
                "description": "a valid unified diff (the output of `git diff` / `diff -u`)",
            },
        },
        "required": ["diff"],
    }

    def __init__(self, applier: PatchApplier, approver: Approver | None = None,
                 on_change: Callable[[list[str]], None] | None = None) -> None:
        self._applier = applier
        self._approver = approver
        self._on_change = on_change

    def run(self, diff: str = "") -> ToolResult:
        if not diff:
            return ToolResult(ok=False, error="missing `diff`")
        if self._approver and not self._approver.approve(diff, summary="apply unified diff"):
            return ToolResult(ok=False, error="user rejected the diff")
        res = self._applier.apply_diff(diff)
        if res.ok and self._on_change is not None and res.touched:
            try:
                self._on_change(list(res.touched))
            except Exception:                                 # noqa: BLE001
                pass
        return ToolResult(ok=res.ok, data={"touched": res.touched}, error=res.error)
