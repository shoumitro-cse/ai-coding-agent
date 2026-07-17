"""review/approver_cli.py — `CliApprover` (terminal y/n).

Terminal-backed implementation of the :class:`Approver` interface.
Write/edit tools call ``approve(diff_text, summary)`` before applying a
patch unless CLI was started with ``--auto-approve``.

Run-time state diagram (ASCII):

        WriteFileTool / ApplyPatchTool / edit tool
                                        |
                                        v
                CliApprover.approve(diff_text, summary="")
                                        |
                    +---------+----------+
                    | auto_approve?      |
                    +---------+----------+
                            yes              no
                             |               |
                             v               v
                    return True     write summary to stderr (if any)
                                                     render diff via DiffViewer
                                                     write "Apply this change? [y/N]: "
                                                     flush stderr
                                                                    |
                                                                    v
                                                     input().strip().lower()
                                                                    |
                                        +-------------+--------------+
                                        |                            |
                                 EOFError                 user typed answer
                                        |                            |
                                        v                            v
                            return False              answer in {"y", "yes"}?
                                                                                                |
                                                                            +---------+---------+
                                                                            |                   |
                                                                         yes                  no
                                                                            |                   |
                                                                            v                   v
                                                                    return True        return False

Optional / default-constructed collaborators:

    CliApprover constructor
        viewer        DiffViewer       required; converts raw diff text into
                                                                     terminal-friendly display text
        auto_approve  bool = False     True means skip prompt and approve all

    External streams
        sys.stderr    used for summary, rendered diff, and prompt text
        input()       reads the user's approval answer from stdin

Return contract:
        True  -> caller may apply the change
        False -> caller must reject/abort the change
"""
from __future__ import annotations

import sys

from agent.review.approval import Approver
from agent.review.diff_view import DiffViewer


class CliApprover(Approver):
    def __init__(self, viewer: DiffViewer, auto_approve: bool = False) -> None:
        self._viewer = viewer; self._auto = auto_approve

    def approve(self, diff_text: str, summary: str = "") -> bool:
        if self._auto:
            return True
        sys.stderr.write((summary + "\n") if summary else "")
        sys.stderr.write(self._viewer.render(diff_text) + "\n")
        sys.stderr.write("Apply this change? [y/N]: "); sys.stderr.flush()
        try:
            answer = input().strip().lower()
        except EOFError:
            return False
        return answer in {"y", "yes"}
