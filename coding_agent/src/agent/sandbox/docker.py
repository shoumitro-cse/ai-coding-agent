"""sandbox/docker.py — `DockerSandbox` (plan §11 step 3).

Spawns one disposable ``docker run --rm`` container per :py:meth:`exec`
call.  Defaults: ``--network=none``, read-only rootfs, ``--cap-drop=ALL``,
``--user 1000:1000``, ``--memory``, ``--cpus``, ``--pids-limit`` from
:class:`SandboxPolicy`.

Docker availability is detected lazily; if the daemon is missing,
:py:meth:`exec` returns a :class:`SandboxResult` with ``exit_code=127``
and a clear error in ``stderr`` rather than raising.
"""
from __future__ import annotations

import shutil
import subprocess
import time
import uuid
from pathlib import Path

from agent.sandbox.base import Sandbox, SandboxResult
from agent.sandbox.policy import SandboxPolicy


class DockerSandbox(Sandbox):
    """Recommended sandbox for untrusted code."""

    def __init__(self, policy: SandboxPolicy,
                 cwd: Path | str | None = None,
                 *, image: str | None = None) -> None:
        super().__init__(policy)
        self._cwd = Path(cwd).resolve() if cwd else None
        self._image = image or policy.image
        self._docker_bin = shutil.which("docker")

    # -- public --------------------------------------------------------

    def available(self) -> bool:
        return self._docker_bin is not None

    def exec(self, argv, *, timeout_sec=None, cwd=None, env=None,
             stdin=None) -> SandboxResult:
        if not self._docker_bin:
            return SandboxResult(127, "", "docker binary not found", False, 0.0)
        name = f"agent-{uuid.uuid4().hex[:8]}"
        timeout = int(timeout_sec or self._policy.timeout_s)
        cmd = self._build_command(name, argv, env)
        t0 = time.monotonic()
        try:
            r = subprocess.run(cmd,
                               input=stdin,
                               capture_output=True, text=True,
                               timeout=timeout)
            return SandboxResult(
                r.returncode,
                r.stdout[-20_000:],
                r.stderr[-20_000:],
                duration_s=time.monotonic() - t0,
            )
        except subprocess.TimeoutExpired as e:
            self._kill(name)
            return SandboxResult(
                124,
                (e.stdout or "")[-20_000:] if isinstance(e.stdout, str) else "",
                ((e.stderr or "") if isinstance(e.stderr, str) else "")
                    + f"\n[timeout after {timeout}s]",
                timed_out=True,
                duration_s=time.monotonic() - t0,
            )
        except FileNotFoundError:
            return SandboxResult(127, "", "docker binary disappeared", False, 0.0)

    def write(self, path: str, content: str) -> None:
        """Write a file into the bind-mounted cwd (host side).

        DockerSandbox uses a bind mount, so writing on the host is the
        simplest way to make the file appear inside the container.
        """
        if self._cwd is None:
            raise RuntimeError("DockerSandbox: no cwd configured for write()")
        p = Path(path)
        target = (p if p.is_absolute() else (self._cwd / p)).resolve()
        if target != self._cwd and self._cwd not in target.parents:
            raise PermissionError(f"path escapes sandbox cwd: {path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    def cleanup(self) -> None:
        # Containers are --rm so nothing to do.
        return

    # -- internal ------------------------------------------------------

    def _build_command(self, name: str, argv: list[str],
                       env: dict[str, str] | None) -> list[str]:
        pol = self._policy
        cmd: list[str] = [
            self._docker_bin or "docker", "run", "--rm",
            "--name", name,
            "--workdir", "/work",
            "--memory",     f"{pol.memory_mb}m",
            "--cpus",       f"{pol.cpu}",
            "--pids-limit", str(pol.pids_limit),
            "--read-only",
            "--tmpfs", "/tmp:size=128m",
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--user", "1000:1000",
        ]
        if not pol.network:
            cmd += ["--network", "none"]
        if self._cwd is not None:
            cmd += ["--mount",
                    f"type=bind,source={self._cwd},target=/work"]
        for k, v in (env or {}).items():
            cmd += ["-e", f"{k}={v}"]
        cmd.append(self._image)
        cmd.extend(argv)
        return cmd

    @staticmethod
    def _kill(name: str) -> None:
        try:
            subprocess.run(["docker", "kill", name],
                           capture_output=True, timeout=5)
        except Exception:                               # pragma: no cover
            pass
