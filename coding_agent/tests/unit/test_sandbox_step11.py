"""tests/unit/test_sandbox_step11.py — plan §11 unit tests.

Covers `Sandbox` ABC defaults, `SandboxResult.duration_s`,
`LocalSandbox` (exec/write/cwd containment/timeout/stdin), `DockerSandbox`
(command-shape construction + missing-binary fallback), and the new
`SandboxedShellTool` adapter.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from agent.sandbox import (
    DockerSandbox, LocalSandbox, Sandbox, SandboxedShellTool,
    SandboxPolicy, SandboxResult,
)
from agent.safety import (
    IgnoreMatcher, Mode, PermissionPolicy, SafetyConfig, SafetyGate,
)


# ============================================================================
# fixtures
# ============================================================================

@pytest.fixture
def tiny_policy() -> SandboxPolicy:
    return SandboxPolicy(cpu=1.0, memory_mb=512, timeout_s=5,
                         network=False, pids_limit=64)


# ============================================================================
# SandboxResult / Sandbox ABC
# ============================================================================

def test_sandbox_result_has_duration_field() -> None:
    r = SandboxResult(0, "out", "err")
    assert r.duration_s == 0.0
    assert r.timed_out is False


def test_sandbox_is_abstract() -> None:
    with pytest.raises(TypeError):
        Sandbox(SandboxPolicy())                            # type: ignore[abstract]


def test_sandbox_default_hooks_are_noops(tmp_path: Path,
                                          tiny_policy: SandboxPolicy) -> None:
    sb = LocalSandbox(tiny_policy, tmp_path)
    assert sb.cleanup() is None                             # default no-op survives


# ============================================================================
# LocalSandbox
# ============================================================================

def test_local_sandbox_exec_simple(tmp_path: Path,
                                    tiny_policy: SandboxPolicy) -> None:
    sb = LocalSandbox(tiny_policy, tmp_path)
    res = sb.exec([sys.executable, "-c", "print('hi')"])
    assert res.exit_code == 0
    assert "hi" in res.stdout
    assert res.duration_s >= 0.0


def test_local_sandbox_run_alias(tmp_path: Path,
                                  tiny_policy: SandboxPolicy) -> None:
    """`Sandbox.run` should delegate to `exec` per the plan."""
    sb = LocalSandbox(tiny_policy, tmp_path)
    res = sb.run([sys.executable, "-c", "print('via run')"])
    assert res.exit_code == 0 and "via run" in res.stdout


def test_local_sandbox_stdin(tmp_path: Path,
                              tiny_policy: SandboxPolicy) -> None:
    sb = LocalSandbox(tiny_policy, tmp_path)
    res = sb.exec([sys.executable, "-c", "import sys; print(sys.stdin.read().upper())"],
                  stdin="hello\n")
    assert res.exit_code == 0 and "HELLO" in res.stdout


def test_local_sandbox_timeout(tmp_path: Path,
                                tiny_policy: SandboxPolicy) -> None:
    sb = LocalSandbox(tiny_policy, tmp_path)
    res = sb.exec([sys.executable, "-c",
                    "import time; time.sleep(5)"], timeout_sec=1)
    assert res.timed_out is True
    assert res.exit_code == 124


def test_local_sandbox_write_inside_cwd(tmp_path: Path,
                                         tiny_policy: SandboxPolicy) -> None:
    sb = LocalSandbox(tiny_policy, tmp_path)
    sb.write("nested/file.txt", "hello")
    assert (tmp_path / "nested" / "file.txt").read_text() == "hello"


def test_local_sandbox_write_rejects_escape(tmp_path: Path,
                                             tiny_policy: SandboxPolicy) -> None:
    sb = LocalSandbox(tiny_policy, tmp_path)
    with pytest.raises(PermissionError):
        sb.write("../escapes.txt", "no")


# ============================================================================
# DockerSandbox
# ============================================================================

def test_docker_sandbox_missing_binary(tmp_path: Path,
                                        tiny_policy: SandboxPolicy) -> None:
    """When docker isn't installed, exec returns 127 instead of raising."""
    sb = DockerSandbox(tiny_policy, tmp_path)
    with patch.object(sb, "_docker_bin", None):
        res = sb.exec(["echo", "hi"])
    assert res.exit_code == 127 and "docker" in res.stderr


def test_docker_sandbox_command_construction(tmp_path: Path,
                                              tiny_policy: SandboxPolicy) -> None:
    """Docker invocation must include the per-policy resource flags."""
    sb = DockerSandbox(tiny_policy, tmp_path, image="myimg:1")
    cmd = sb._build_command("agent-X", ["pytest", "-q"], env={"FOO": "1"})
    joined = " ".join(cmd)
    assert "--rm" in cmd and "--name" in cmd and "agent-X" in cmd
    assert "--network" in cmd and "none" in cmd                # network=False default
    assert "--memory" in cmd and "512m" in cmd
    assert "--cpus" in cmd and "1.0" in cmd
    assert "--pids-limit" in cmd and "64" in cmd
    assert "--read-only" in cmd
    assert "--cap-drop" in cmd and "ALL" in cmd
    assert "--user" in cmd and "1000:1000" in cmd
    assert "myimg:1" in cmd and "pytest" in cmd and "-q" in cmd
    assert "FOO=1" in joined
    # bind mount points the host cwd → /work
    assert any(f"source={tmp_path.resolve()}" in arg for arg in cmd)


def test_docker_sandbox_network_opt_in(tmp_path: Path) -> None:
    pol = SandboxPolicy(network=True, memory_mb=256)
    cmd = DockerSandbox(pol, tmp_path)._build_command(
        "n", ["echo", "hi"], env=None)
    # When network is allowed, no --network none flag.
    assert not (
        "--network" in cmd and cmd[cmd.index("--network") + 1] == "none"
    )


def test_docker_sandbox_write_uses_bind_mount(tmp_path: Path,
                                                tiny_policy: SandboxPolicy) -> None:
    sb = DockerSandbox(tiny_policy, tmp_path)
    sb.write("foo.txt", "hi")
    assert (tmp_path / "foo.txt").read_text() == "hi"


def test_docker_sandbox_write_rejects_escape(tmp_path: Path,
                                                tiny_policy: SandboxPolicy) -> None:
    sb = DockerSandbox(tiny_policy, tmp_path)
    with pytest.raises(PermissionError):
        sb.write("../escapes.txt", "no")


# ============================================================================
# SandboxedShellTool
# ============================================================================

def _safety(tmp_path: Path, mode: Mode = Mode.EDIT_AND_RUN) -> SafetyGate:
    return SafetyGate(PermissionPolicy(mode=mode), IgnoreMatcher([]),
                      tmp_path,
                      cfg=SafetyConfig(repo_root=str(tmp_path)))


def test_shell_tool_runs_via_local_sandbox(tmp_path: Path,
                                            tiny_policy: SandboxPolicy) -> None:
    tool = SandboxedShellTool(LocalSandbox(tiny_policy, tmp_path))
    res = tool.run(cmd=[sys.executable, "-c", "print('shell ok')"])
    assert res.ok and "shell ok" in res.data["stdout"]
    assert res.data["exit_code"] == 0


def test_shell_tool_accepts_string_cmd(tmp_path: Path,
                                        tiny_policy: SandboxPolicy) -> None:
    tool = SandboxedShellTool(LocalSandbox(tiny_policy, tmp_path))
    res = tool.run(cmd=f"{sys.executable} -c \"print(1+1)\"")
    assert res.ok and "2" in res.data["stdout"]


def test_shell_tool_rejects_bad_cmd(tmp_path: Path,
                                      tiny_policy: SandboxPolicy) -> None:
    tool = SandboxedShellTool(LocalSandbox(tiny_policy, tmp_path))
    res = tool.run(cmd=123)
    assert not res.ok and "unsupported" in (res.error or "")


def test_shell_tool_routes_through_safety_gate(tmp_path: Path,
                                                 tiny_policy: SandboxPolicy) -> None:
    """A denied command is short-circuited; the sandbox is never invoked."""
    sb = LocalSandbox(tiny_policy, tmp_path)
    gate = SafetyGate(
        PermissionPolicy(mode=Mode.EDIT_AND_RUN),
        IgnoreMatcher([]), tmp_path,
        cfg=SafetyConfig(
            repo_root=str(tmp_path),
            blocked_argvs=[["rm", "-rf", "/"]],
        ),
    )
    tool = SandboxedShellTool(sb, safety=gate)
    res = tool.run(cmd=["rm", "-rf", "/"])
    assert not res.ok and "denied" in (res.error or "")


def test_shell_tool_aliases_includes_run_shell() -> None:
    """Tool exposes `run_shell` alias so existing prompts keep working."""
    assert "run_shell" in (SandboxedShellTool.aliases or ())


def test_shell_tool_timeout_propagates(tmp_path: Path,
                                        tiny_policy: SandboxPolicy) -> None:
    tool = SandboxedShellTool(LocalSandbox(tiny_policy, tmp_path))
    res = tool.run(cmd=[sys.executable, "-c", "import time; time.sleep(5)"],
                   timeout_sec=1)
    assert not res.ok and res.data["timed_out"] is True
