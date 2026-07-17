"""sandbox/local.py — `LocalSandbox` (subprocess + best-effort POSIX rlimits)."""
from __future__ import annotations

import os
import resource
import subprocess
import time
from pathlib import Path

from agent.sandbox.base import Sandbox, SandboxResult
from agent.sandbox.policy import SandboxPolicy


class LocalSandbox(Sandbox):
    """Runs commands in a subprocess. NOT a real isolation boundary —
    use `DockerSandbox` for untrusted code. Provided for free-default dev."""

    def __init__(self, policy: SandboxPolicy, cwd: Path) -> None:
        super().__init__(policy)
        self._cwd = Path(cwd).resolve()

    # -- helpers -------------------------------------------------------

    def _set_limits(self) -> None:
        mem = self._policy.memory_mb * 1024 * 1024
        try:
            resource.setrlimit(resource.RLIMIT_AS,    (mem, mem))
            resource.setrlimit(resource.RLIMIT_CPU,   (self._policy.timeout_s + 1,) * 2)
            resource.setrlimit(resource.RLIMIT_NPROC, (self._policy.pids_limit,) * 2)
        except (ValueError, OSError):
            pass  # not all limits enforceable on every kernel

    def _safe_path(self, path: str) -> Path:
        p = Path(path)
        target = (p if p.is_absolute() else (self._cwd / p)).resolve()
        if target != self._cwd and self._cwd not in target.parents:
            raise PermissionError(f"path escapes sandbox cwd: {path}")
        return target

    # -- public API ----------------------------------------------------

    def exec(self, argv, *, timeout_sec=None, cwd=None, env=None,
             stdin=None) -> SandboxResult:
        timeout = timeout_sec or self._policy.timeout_s
        run_env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
        if env:
            run_env.update(env)
        t0 = time.monotonic()
        try:
            r = subprocess.run(
                argv,
                cwd=cwd or self._cwd,
                env=run_env,
                input=stdin,
                capture_output=True, text=True,
                timeout=timeout,
                preexec_fn=self._set_limits if os.name == "posix" else None,
            )
            return SandboxResult(r.returncode, r.stdout, r.stderr,
                                 duration_s=time.monotonic() - t0)
        except subprocess.TimeoutExpired as e:
            return SandboxResult(124, e.stdout or "",
                                 (e.stderr or "") + "\n[timeout]",
                                 timed_out=True,
                                 duration_s=time.monotonic() - t0)

    def write(self, path: str, content: str) -> None:
        target = self._safe_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    def cleanup(self) -> None:                                  # no-op
        return
