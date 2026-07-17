"""tools/run_shell.py — `RunShellTool` (plan §5).

Class-based implementation of the §5 contract:

* :class:`ShellConfig`   — declarative knobs: cwd, timeout, byte-cap, env allow-list, shell.
* :class:`ShellResult`   — structured result returned from :class:`PtyRunner`.
* :class:`EnvSanitiser`  — projects the parent process env down to a small allow-list.
* :class:`OutputTruncator` — head + tail byte cap so giant logs can't blow the LLM context.
* :class:`PtyRunner`     — runs an argv on a PTY with a hard timeout + SIGKILL on overrun.
* :class:`RunShellTool`  — :class:`Tool` adapter the agent loop calls; gated by :class:`SafetyGate` (§8).

The tool can be wired in two interchangeable modes:

1. **Default / free-offline** — pass ``sandbox=None`` and the tool runs commands
   through :class:`PtyRunner` directly. No Docker required.
2. **Sandbox upgrade** — pass any :class:`agent.sandbox.base.Sandbox`
   (e.g. :class:`LocalSandbox` or :class:`DockerSandbox`); the tool delegates
   to ``sandbox.exec()`` and skips the PTY runner. This is the one-line swap
   recommended by §11.

Both paths still apply :class:`OutputTruncator` so the LLM sees bounded output.
"""
from __future__ import annotations

import os
import resource
import shlex
import signal
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from agent.safety.gate import SafetyGate
from agent.sandbox.base import Sandbox
from agent.tools.base import Tool, ToolResult


def _shell_error(exit_code: int, stderr: str, stdout: str = "") -> str:
    """Build a one-line error tail from process output for loop summaries."""
    tail = (stderr or "").strip() or (stdout or "").strip()
    if not tail:
        return f"exit {exit_code}"
    last = tail.splitlines()[-1].strip()
    if len(last) > 240:
        last = last[:237] + "..."
    return f"exit {exit_code}: {last}"


# ============================================================================
# Step 0 — config + result dataclass
# ============================================================================

@dataclass
class ShellConfig:
    """Declarative knobs for :class:`PtyRunner` / :class:`RunShellTool`."""
    cwd:           str
    timeout_sec:   int        = 30
    max_bytes_out: int        = 64_000
    env_allowlist: list[str]  = field(
        default_factory=lambda: ["PATH", "HOME", "LANG", "LC_ALL", "TERM"],
    )
    shell:         bool       = False                       # opt-in shell=True
    memory_mb:     int        = 1024                        # rlimit (best effort)


@dataclass
class ShellResult:
    """Outcome of a single shell invocation."""
    cmd:        list[str]
    exit_code:  int
    stdout:     str
    stderr:     str
    duration_s: float
    timed_out:  bool = False


# ============================================================================
# Step 1 — EnvSanitiser
# ============================================================================

class EnvSanitiser:
    """Project the parent env down to a small allow-list.

    Default = ``PATH`` + ``HOME`` + ``LANG``. Anything else (notably
    ``OPENAI_API_KEY``, ``AWS_*``, etc.) is dropped before we hand the
    env to a child process.
    """

    def __init__(self, allowlist: list[str]) -> None:
        self._allow = set(allowlist or [])

    def project(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        out = {k: v for k, v in os.environ.items() if k in self._allow}
        # Always provide a sane PATH fallback so `pytest` / `git` resolve.
        out.setdefault("PATH", "/usr/local/bin:/usr/bin:/bin")
        if extra:
            out.update(extra)
        return out

    @property
    def allowlist(self) -> list[str]:
        return sorted(self._allow)


# ============================================================================
# Step 2 — OutputTruncator
# ============================================================================

class OutputTruncator:
    """Cap stdout/stderr to ``head + tail`` bytes for LLM-friendly returns."""

    _SEP = "\n[... truncated {removed} bytes ...]\n"

    def __init__(self, max_bytes: int) -> None:
        self._max = max(0, int(max_bytes))

    def truncate(self, text: str) -> str:
        if self._max <= 0 or text is None:
            return text or ""
        b = text.encode("utf-8", errors="replace")
        if len(b) <= self._max:
            return text
        # Reserve room for the separator marker.
        sep_template = self._SEP.format(removed=len(b) - self._max)
        budget = max(0, self._max - len(sep_template.encode("utf-8")))
        head_n = budget // 2
        tail_n = budget - head_n
        head = b[:head_n].decode("utf-8", errors="replace")
        tail = b[-tail_n:].decode("utf-8", errors="replace") if tail_n else ""
        return head + sep_template + tail


# ============================================================================
# Step 3 — PtyRunner
# ============================================================================

class PtyRunner:
    """Run an argv with a hard timeout; SIGKILL the whole process group on overrun.

    Uses ``subprocess.Popen`` with ``start_new_session=True`` (POSIX) so
    we own the process group and can ``killpg(SIGKILL)`` to clean up
    orphaned children — important for hung test runners.

    Note: a *real* PTY (via the stdlib :mod:`pty` module) is only
    needed when the child probes ``isatty()`` (e.g. ``pytest --color``).
    For correctness/portability we use pipes by default; subclasses can
    override :meth:`_make_io` to return a PTY pair when needed.
    """

    def __init__(self, cfg: ShellConfig, env: EnvSanitiser) -> None:
        self.cfg = cfg
        self.env = env

    # -- public --------------------------------------------------------------

    def run(self, argv: list[str], *, timeout_sec: int | None = None,
            cwd: str | None = None) -> ShellResult:
        if not argv:
            return ShellResult(argv, 1, "", "empty argv", 0.0, False)
        timeout = int(timeout_sec or self.cfg.timeout_sec)
        run_cwd = str(cwd or self.cfg.cwd)
        run_env = self.env.project()

        if self.cfg.shell:
            cmd: list[str] | str = " ".join(shlex.quote(a) for a in argv)
            shell = True
        else:
            cmd = list(argv)
            shell = False

        start = time.monotonic()
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=run_cwd, env=run_env,
                shell=shell,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                stdin=subprocess.DEVNULL,
                text=True,
                start_new_session=(os.name == "posix"),
                preexec_fn=self._preexec if os.name == "posix" else None,
            )
        except (FileNotFoundError, PermissionError, OSError) as e:
            return ShellResult(argv, 127, "", f"exec failed: {e}",
                               time.monotonic() - start, False)

        timed_out = False
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
            exit_code = int(proc.returncode)
        except subprocess.TimeoutExpired:
            timed_out = True
            self._kill_group(proc)
            try:
                stdout, stderr = proc.communicate(timeout=2.0)
            except subprocess.TimeoutExpired:
                stdout, stderr = "", ""
            exit_code = 124                                  # GNU `timeout` convention
            stderr = (stderr or "") + f"\n[timed out after {timeout}s]"

        return ShellResult(
            cmd=argv, exit_code=exit_code,
            stdout=stdout or "", stderr=stderr or "",
            duration_s=time.monotonic() - start,
            timed_out=timed_out,
        )

    # -- helpers -------------------------------------------------------------

    def _preexec(self) -> None:                            # pragma: no cover
        """POSIX-only: best-effort rlimits for memory + CPU."""
        try:
            mem = int(self.cfg.memory_mb) * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
            resource.setrlimit(
                resource.RLIMIT_CPU,
                (self.cfg.timeout_sec + 5, self.cfg.timeout_sec + 5),
            )
        except (ValueError, OSError):
            pass

    @staticmethod
    def _kill_group(proc: subprocess.Popen) -> None:
        """SIGKILL the entire process group (catches double-fork servers)."""
        if os.name != "posix":
            try: proc.kill()
            except Exception: pass                          # noqa: BLE001
            return
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            try: proc.kill()
            except Exception: pass                          # noqa: BLE001


# ============================================================================
# Step 4 — RunShellTool (orchestrator)
# ============================================================================

class RunShellTool(Tool):
    """Tool adapter the agent loop calls; gated by :class:`SafetyGate` (§8).

    Two construction modes:

    1. **Sandbox-backed** (existing call site)::

           RunShellTool(sandbox=local_sandbox, gate=safety_gate)

       Commands are routed through ``sandbox.exec(argv, timeout_sec=…)``.
       Output is still passed through :class:`OutputTruncator`.

    2. **Standalone PtyRunner** (plan §5 default)::

           RunShellTool(sandbox=None, gate=safety_gate,
                         cfg=ShellConfig(cwd="/repo", timeout_sec=30))

       Commands run via :class:`PtyRunner` directly. No Docker.

    The tool exposes itself under both ``run_shell`` (legacy) and
    ``run_command`` (plan §5 contract) — :attr:`aliases` is read by
    :class:`agent.tools.registry.ToolRegistry`.
    """

    name    = "run_shell"
    aliases = ("run_command",)
    schema  = {
        "type": "object",
        "properties": {
            "cmd":         {"type": ["string", "array"]},
            "timeout_sec": {"type": ["integer", "null"], "default": 30},
        },
        "required": ["cmd"],
    }

    def __init__(
        self,
        sandbox: Sandbox | None,
        gate:    SafetyGate,
        *,
        cfg:     ShellConfig | None = None,
        cwd:     Path | str | None  = None,
    ) -> None:
        self._sandbox = sandbox
        self._gate    = gate

        # If no explicit cfg, derive sensible defaults so the tool stays
        # backward-compatible with `RunShellTool(sandbox, gate)`.
        if cfg is None:
            default_cwd = str(cwd) if cwd is not None else os.getcwd()
            cfg = ShellConfig(cwd=default_cwd)
        self._cfg = cfg

        # PtyRunner is built unconditionally; only used when sandbox is None.
        self._runner = PtyRunner(cfg, EnvSanitiser(cfg.env_allowlist))
        self._trunc  = OutputTruncator(cfg.max_bytes_out)

    # ---------- Tool API ----------

    def run(self, cmd, timeout_sec: int | None = None) -> ToolResult:
        argv = self._normalise_argv(cmd)
        if not argv:
            return ToolResult(ok=False, error="empty cmd")

        decision = self._gate.check_command(" ".join(argv))
        if not decision.allow:
            return ToolResult(ok=False,
                              error=f"safety gate refused: {decision.reason}")

        timeout = timeout_sec or self._cfg.timeout_sec

        if self._sandbox is not None:
            sb_res = self._sandbox.exec(argv, timeout_sec=timeout)
            data = {
                "cmd":        argv,
                "exit_code":  sb_res.exit_code,
                "stdout":     self._trunc.truncate(sb_res.stdout),
                "stderr":     self._trunc.truncate(sb_res.stderr),
                "timed_out":  bool(getattr(sb_res, "timed_out", False)),
            }
            return ToolResult(
                ok=sb_res.exit_code == 0,
                data=data,
                error=None if sb_res.exit_code == 0
                else _shell_error(sb_res.exit_code, sb_res.stderr, sb_res.stdout),
            )

        res = self._runner.run(argv, timeout_sec=timeout)
        data = asdict(res)
        data["stdout"] = self._trunc.truncate(res.stdout)
        data["stderr"] = self._trunc.truncate(res.stderr)
        return ToolResult(
            ok=res.exit_code == 0,
            data=data,
            error=None if res.exit_code == 0
            else _shell_error(res.exit_code, res.stderr, res.stdout),
        )

    # ---------- helpers ----------

    @staticmethod
    def _normalise_argv(cmd) -> list[str]:
        if isinstance(cmd, list):
            return [str(x) for x in cmd]
        if isinstance(cmd, str):
            s = cmd.strip()
            return shlex.split(s) if s else []
        return []
