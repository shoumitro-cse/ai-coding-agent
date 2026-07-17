"""tests/unit/test_run_shell.py — unit tests for plan §5 classes.

Covers `ShellConfig`, `ShellResult`, `EnvSanitiser`, `OutputTruncator`,
`PtyRunner`, and `RunShellTool` (both Sandbox-backed and standalone modes).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from agent.safety.gate import GateDecision, SafetyGate
from agent.safety.ignore import IgnoreMatcher
from agent.safety.permissions import Mode, PermissionPolicy
from agent.sandbox.base import Sandbox, SandboxResult
from agent.sandbox.policy import SandboxPolicy
from agent.tools.run_shell import (
    EnvSanitiser, OutputTruncator, PtyRunner,
    RunShellTool, ShellConfig, ShellResult,
)


# ============================================================================
# fixtures
# ============================================================================

def _gate(tmp_path: Path, mode: str = "edit_and_run") -> SafetyGate:
    pol = PermissionPolicy(mode=Mode(mode))
    ign = IgnoreMatcher.from_file(tmp_path / ".agentignore")
    return SafetyGate(pol, ign, tmp_path)


class _StubSandbox(Sandbox):
    def __init__(self, result: SandboxResult) -> None:
        super().__init__(SandboxPolicy())
        self._result = result
        self.calls: list[tuple] = []

    def exec(self, argv, *, timeout_sec=None, cwd=None, env=None):
        self.calls.append((tuple(argv), timeout_sec))
        return self._result


# ============================================================================
# ShellConfig / ShellResult
# ============================================================================

def test_shell_config_defaults() -> None:
    c = ShellConfig(cwd="/tmp")
    assert c.timeout_sec == 30
    assert c.max_bytes_out == 64_000
    assert "PATH" in c.env_allowlist
    assert c.shell is False


def test_shell_result_fields() -> None:
    r = ShellResult(["ls"], 0, "out", "", 0.1)
    assert r.timed_out is False
    assert r.exit_code == 0


# ============================================================================
# EnvSanitiser
# ============================================================================

def test_env_sanitiser_filters(monkeypatch) -> None:
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    monkeypatch.setenv("HOME", "/tmp")
    e = EnvSanitiser(["PATH", "HOME"])
    out = e.project()
    assert out["PATH"] == "/usr/bin"
    assert out["HOME"] == "/tmp"
    assert "OPENAI_API_KEY" not in out


def test_env_sanitiser_path_fallback(monkeypatch) -> None:
    """Always supplies PATH even if it's missing from the parent env."""
    monkeypatch.delenv("PATH", raising=False)
    out = EnvSanitiser([]).project()
    assert "PATH" in out and out["PATH"]


def test_env_sanitiser_extra_overrides() -> None:
    out = EnvSanitiser(["PATH"]).project({"X": "1"})
    assert out["X"] == "1"


def test_env_sanitiser_allowlist_property() -> None:
    e = EnvSanitiser(["B", "A"])
    assert e.allowlist == ["A", "B"]


# ============================================================================
# OutputTruncator
# ============================================================================

def test_truncator_short_text_passthrough() -> None:
    t = OutputTruncator(1000)
    assert t.truncate("hello") == "hello"


def test_truncator_caps_long_text() -> None:
    big = "x" * 10_000
    t = OutputTruncator(500)
    out = t.truncate(big)
    assert len(out.encode("utf-8")) <= 500
    assert "truncated" in out


def test_truncator_keeps_head_and_tail() -> None:
    text = "HEAD" + ("-" * 5_000) + "TAIL"
    out = OutputTruncator(120).truncate(text)
    assert "HEAD" in out and "TAIL" in out
    assert "truncated" in out


def test_truncator_zero_disables() -> None:
    big = "x" * 10_000
    assert OutputTruncator(0).truncate(big) == big


def test_truncator_handles_none() -> None:
    assert OutputTruncator(100).truncate(None) == ""        # type: ignore[arg-type]


# ============================================================================
# PtyRunner
# ============================================================================

def test_pty_runner_success(tmp_path: Path) -> None:
    cfg = ShellConfig(cwd=str(tmp_path))
    r = PtyRunner(cfg, EnvSanitiser(cfg.env_allowlist))
    res = r.run([sys.executable, "-c", "print('hi')"])
    assert res.exit_code == 0
    assert "hi" in res.stdout
    assert res.timed_out is False
    assert res.duration_s >= 0


def test_pty_runner_nonzero_exit(tmp_path: Path) -> None:
    cfg = ShellConfig(cwd=str(tmp_path))
    r = PtyRunner(cfg, EnvSanitiser(cfg.env_allowlist))
    res = r.run([sys.executable, "-c", "import sys; sys.exit(7)"])
    assert res.exit_code == 7


def test_pty_runner_stderr_captured(tmp_path: Path) -> None:
    cfg = ShellConfig(cwd=str(tmp_path))
    r = PtyRunner(cfg, EnvSanitiser(cfg.env_allowlist))
    res = r.run([sys.executable, "-c",
                  "import sys; sys.stderr.write('boom'); sys.exit(1)"])
    assert "boom" in res.stderr
    assert res.exit_code == 1


def test_pty_runner_timeout_kills(tmp_path: Path) -> None:
    cfg = ShellConfig(cwd=str(tmp_path), timeout_sec=1)
    r = PtyRunner(cfg, EnvSanitiser(cfg.env_allowlist))
    res = r.run([sys.executable, "-c", "import time; time.sleep(10)"],
                timeout_sec=1)
    assert res.timed_out is True
    assert res.exit_code == 124
    assert "timed out" in res.stderr


def test_pty_runner_unknown_binary(tmp_path: Path) -> None:
    cfg = ShellConfig(cwd=str(tmp_path))
    r = PtyRunner(cfg, EnvSanitiser(cfg.env_allowlist))
    res = r.run(["/no/such/binary-xyz"])
    assert res.exit_code == 127
    assert "exec failed" in res.stderr


def test_pty_runner_empty_argv(tmp_path: Path) -> None:
    cfg = ShellConfig(cwd=str(tmp_path))
    r = PtyRunner(cfg, EnvSanitiser(cfg.env_allowlist))
    res = r.run([])
    assert res.exit_code == 1


def test_pty_runner_env_isolated(tmp_path: Path, monkeypatch) -> None:
    """Child must NOT inherit non-allow-listed parent env vars."""
    monkeypatch.setenv("LEAKED_SECRET", "topsecret")
    cfg = ShellConfig(cwd=str(tmp_path))                    # default allow-list
    r = PtyRunner(cfg, EnvSanitiser(cfg.env_allowlist))
    res = r.run([sys.executable, "-c",
                 "import os; print(os.environ.get('LEAKED_SECRET','NONE'))"])
    assert res.exit_code == 0
    assert "NONE" in res.stdout


@pytest.mark.skipif(os.name != "posix", reason="POSIX-only group kill semantics")
def test_pty_runner_kills_process_group(tmp_path: Path) -> None:
    """Hung child + spawned grandchild are both killed via SIGKILL on the group."""
    script = (
        "import os, time; "
        "p = os.fork()\n"
        "if p == 0:\n"
        "    time.sleep(30)\n"
        "else:\n"
        "    time.sleep(30)"
    )
    cfg = ShellConfig(cwd=str(tmp_path), timeout_sec=1)
    r = PtyRunner(cfg, EnvSanitiser(cfg.env_allowlist))
    res = r.run([sys.executable, "-c", script], timeout_sec=1)
    assert res.timed_out is True


# ============================================================================
# RunShellTool — standalone (no sandbox)
# ============================================================================

def test_runshell_standalone_runs_via_pty(tmp_path: Path) -> None:
    cfg = ShellConfig(cwd=str(tmp_path))
    tool = RunShellTool(sandbox=None, gate=_gate(tmp_path), cfg=cfg)
    out = tool.run(cmd=[sys.executable, "-c", "print(2+2)"])
    assert out.ok is True
    assert "4" in out.data["stdout"]
    assert out.data["exit_code"] == 0


def test_runshell_string_cmd_split(tmp_path: Path) -> None:
    cfg = ShellConfig(cwd=str(tmp_path))
    tool = RunShellTool(None, _gate(tmp_path), cfg=cfg)
    out = tool.run(cmd=f"{sys.executable} -c 'print(\"ok\")'")
    assert out.ok is True
    assert "ok" in out.data["stdout"]


def test_runshell_empty_cmd_rejected(tmp_path: Path) -> None:
    tool = RunShellTool(None, _gate(tmp_path),
                        cfg=ShellConfig(cwd=str(tmp_path)))
    out = tool.run(cmd="")
    assert out.ok is False
    assert "empty" in (out.error or "")


def test_runshell_truncates_large_output(tmp_path: Path) -> None:
    cfg = ShellConfig(cwd=str(tmp_path), max_bytes_out=200)
    tool = RunShellTool(None, _gate(tmp_path), cfg=cfg)
    big_script = "print('x' * 5000)"
    out = tool.run(cmd=[sys.executable, "-c", big_script])
    assert out.ok is True
    assert len(out.data["stdout"].encode("utf-8")) <= 200
    assert "truncated" in out.data["stdout"]


def test_runshell_timeout_surfaces(tmp_path: Path) -> None:
    cfg = ShellConfig(cwd=str(tmp_path), timeout_sec=1)
    tool = RunShellTool(None, _gate(tmp_path), cfg=cfg)
    out = tool.run(cmd=[sys.executable, "-c",
                        "import time; time.sleep(10)"], timeout_sec=1)
    assert out.ok is False
    assert out.data["timed_out"] is True
    assert out.data["exit_code"] == 124


def test_runshell_default_cfg_when_none(tmp_path: Path) -> None:
    """No cfg → ShellConfig is auto-derived from cwd."""
    tool = RunShellTool(None, _gate(tmp_path), cwd=tmp_path)
    out = tool.run(cmd=[sys.executable, "-c", "print('hi')"])
    assert out.ok is True


# ============================================================================
# RunShellTool — Sandbox-backed (legacy ctor compat)
# ============================================================================

def test_runshell_delegates_to_sandbox(tmp_path: Path) -> None:
    fake = _StubSandbox(SandboxResult(0, "from-sandbox", "", False))
    tool = RunShellTool(fake, _gate(tmp_path),
                        cfg=ShellConfig(cwd=str(tmp_path)))
    out = tool.run(cmd=["pytest", "-q"], timeout_sec=15)
    assert out.ok is True
    assert out.data["stdout"] == "from-sandbox"
    assert fake.calls == [(("pytest", "-q"), 15)]


def test_runshell_sandbox_truncates_too(tmp_path: Path) -> None:
    fake = _StubSandbox(SandboxResult(0, "x" * 5000, "", False))
    tool = RunShellTool(fake, _gate(tmp_path),
                        cfg=ShellConfig(cwd=str(tmp_path), max_bytes_out=200))
    out = tool.run(cmd=["echo"])
    assert len(out.data["stdout"].encode("utf-8")) <= 200


def test_runshell_sandbox_nonzero_marks_failure(tmp_path: Path) -> None:
    fake = _StubSandbox(SandboxResult(2, "", "ouch", False))
    tool = RunShellTool(fake, _gate(tmp_path),
                        cfg=ShellConfig(cwd=str(tmp_path)))
    out = tool.run(cmd=["pytest"])
    assert out.ok is False
    assert "exit 2" in (out.error or "")


# ============================================================================
# RunShellTool — safety gating
# ============================================================================

def test_runshell_blocked_in_read_only(tmp_path: Path) -> None:
    tool = RunShellTool(None, _gate(tmp_path, "read_only"),
                        cfg=ShellConfig(cwd=str(tmp_path)))
    out = tool.run(cmd=[sys.executable, "-c", "print(1)"])
    assert out.ok is False
    assert "safety gate refused" in (out.error or "")


def test_runshell_blocked_in_edit_mode(tmp_path: Path) -> None:
    tool = RunShellTool(None, _gate(tmp_path, "edit"),
                        cfg=ShellConfig(cwd=str(tmp_path)))
    out = tool.run(cmd=["ls"])
    assert out.ok is False


def test_runshell_blocked_by_deny_substring(tmp_path: Path, monkeypatch) -> None:
    pol = PermissionPolicy(mode=Mode("edit_and_run"))
    object.__setattr__(pol, "deny_commands", ("rm -rf /",))
    ign = IgnoreMatcher.from_file(tmp_path / ".agentignore")
    gate = SafetyGate(pol, ign, tmp_path)
    tool = RunShellTool(None, gate, cfg=ShellConfig(cwd=str(tmp_path)))
    out = tool.run(cmd="rm -rf /")
    assert out.ok is False
    assert "denied" in (out.error or "")


# ============================================================================
# Tool-registry alias wiring
# ============================================================================

def test_runshell_aliases_register(tmp_path: Path) -> None:
    from agent.tools.registry import ToolRegistry
    tool = RunShellTool(None, _gate(tmp_path),
                        cfg=ShellConfig(cwd=str(tmp_path)))
    reg = ToolRegistry([tool])
    # Both `run_shell` (legacy) and `run_command` (plan §5) must resolve.
    assert "run_shell" in reg.names()
    assert "run_command" in reg.names()
    assert reg.get("run_command") is tool


def test_runshell_schema_shape() -> None:
    schema = RunShellTool.schema
    assert schema["type"] == "object"
    assert "cmd" in schema["properties"]
    assert "timeout_sec" in schema["properties"]
    assert schema["required"] == ["cmd"]
