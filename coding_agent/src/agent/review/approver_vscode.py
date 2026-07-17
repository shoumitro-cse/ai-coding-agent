"""review/approver_vscode.py — `VscodeApprover`. Skeleton."""
from __future__ import annotations

from agent.review.approval import Approver


class VscodeApprover(Approver):
    """Bridges to the VS Code extension via a JSON-RPC pipe (skeleton)."""

    def __init__(self, pipe_path: str) -> None:
        self._pipe = pipe_path

    def approve(self, diff_text: str, summary: str = "") -> bool:  # noqa: ARG002
        raise NotImplementedError("VscodeApprover: implement extension RPC.")
