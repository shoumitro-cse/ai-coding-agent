"""sandbox/shell_tool.py — `SandboxedShellTool` (plan §11 step 4).

Drop-in replacement for :class:`agent.tools.run_shell.RunShellTool` when
``[sandbox].enabled = true`` in the config.  Same `Tool` surface, so
the agent loop doesn't notice the difference; the only swap is at boot.
"""
from __future__ import annotations

import shlex
from typing import Any

from agent.safety.gate import SafetyGate
from agent.sandbox.base import Sandbox
from agent.tools.base import Tool, ToolResult


class SandboxedShellTool(Tool):
    name = "run_command"
    aliases = ("run_shell",)
    schema = {
        "type": "object",
        "description": "Run a command inside the sandboxed runtime.",
        "properties": {
            "cmd":         {"oneOf": [{"type": "string"},
                                       {"type": "array",
                                        "items": {"type": "string"}}]},
            "timeout_sec": {"type": "integer", "minimum": 1},
            "stdin":       {"type": "string"},
        },
        "required": ["cmd"],
    }

    def __init__(self, sandbox: Sandbox,
                 safety: SafetyGate | None = None) -> None:
        self._sandbox = sandbox
        self._safety = safety

    def run(self, cmd: Any, timeout_sec: int | None = None,
            stdin: str | None = None) -> ToolResult:
        try:
            argv = self._coerce_argv(cmd)
        except ValueError as e:
            return ToolResult(ok=False, error=str(e))

        if self._safety is not None:
            d = self._safety.check_command(" ".join(argv))
            if not d.allow:
                return ToolResult(ok=False, error=f"denied: {d.reason}")

        res = self._sandbox.exec(argv, timeout_sec=timeout_sec, stdin=stdin)
        return ToolResult(
            ok=(res.exit_code == 0 and not res.timed_out),
            data={
                "exit_code":  res.exit_code,
                "stdout":     res.stdout,
                "stderr":     res.stderr,
                "timed_out":  res.timed_out,
                "duration_s": res.duration_s,
            },
            error=None if res.exit_code == 0 and not res.timed_out
                  else (f"timeout after {timeout_sec or '?'}s"
                        if res.timed_out else f"exit {res.exit_code}"),
        )

    @staticmethod
    def _coerce_argv(cmd: Any) -> list[str]:
        if isinstance(cmd, list):
            if not cmd or not all(isinstance(x, str) for x in cmd):
                raise ValueError("cmd: list must be non-empty list[str]")
            return list(cmd)
        if isinstance(cmd, str):
            argv = shlex.split(cmd)
            if not argv:
                raise ValueError("cmd: empty string")
            return argv
        raise ValueError(f"cmd: unsupported type {type(cmd).__name__}")
