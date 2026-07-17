"""sandbox/base.py — `Sandbox` ABC + `SandboxResult` (plan §11)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from agent.sandbox.policy import SandboxPolicy


@dataclass
class SandboxResult:
    exit_code:  int
    stdout:     str
    stderr:     str
    timed_out:  bool  = False
    duration_s: float = 0.0


class Sandbox(ABC):
    """Common surface for every sandbox backend.

    Subclasses MUST implement :py:meth:`exec` (a.k.a. ``run`` — kept as
    an alias).  The optional :py:meth:`write` and :py:meth:`cleanup`
    methods default to no-ops so trivial backends don't have to spell
    them out.
    """

    def __init__(self, policy: SandboxPolicy) -> None:
        self._policy = policy

    @property
    def policy(self) -> SandboxPolicy:
        return self._policy

    @abstractmethod
    def exec(self, argv: list[str], *, timeout_sec: int | None = None,
             cwd: str | None = None,
             env: dict[str, str] | None = None,
             stdin: str | None = None) -> SandboxResult: ...

    # Plan §11 alias — same surface, more familiar name.
    def run(self, argv: list[str], *, timeout_sec: int | None = None,
            cwd: str | None = None,
            env: dict[str, str] | None = None,
            stdin: str | None = None) -> SandboxResult:
        return self.exec(argv, timeout_sec=timeout_sec, cwd=cwd,
                         env=env, stdin=stdin)

    # -- optional hooks (no-op by default) -----------------------------

    def write(self, path: str, content: str) -> None:
        """Write a file inside the sandbox.  Default = no-op."""
        return

    def cleanup(self) -> None:
        """Tear down any per-session state.  Default = no-op."""
        return
