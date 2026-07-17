"""tests/unit/test_safety_step8.py — plan §8 unit tests.

Covers `PathPolicy`, `CommandPolicy`, `RateLimiter`, `AuditLog`, plus
the new `SafetyGate.check_write` / `check_tool` orchestrator surface.
Legacy `SafetyGate.check_path` / `check_command` semantics are covered
by `tests/unit/test_safety.py`; this file only adds the §8 surface.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.safety import (
    AuditLog, CommandPolicy, IgnoreMatcher, Mode, PathPolicy,
    PermissionPolicy, PolicyDenied, RateLimiter, SafetyConfig, SafetyGate,
)


# ============================================================================
# PathPolicy
# ============================================================================

def test_path_policy_accepts_inside_repo(tmp_path: Path) -> None:
    pol = PathPolicy(tmp_path)
    p = pol.check("a/b.txt")
    assert p == (tmp_path / "a" / "b.txt").resolve()


def test_path_policy_rejects_traversal(tmp_path: Path) -> None:
    pol = PathPolicy(tmp_path)
    with pytest.raises(PolicyDenied, match="escapes repo root"):
        pol.check("../evil.txt")


def test_path_policy_rejects_absolute_outside(tmp_path: Path) -> None:
    pol = PathPolicy(tmp_path)
    with pytest.raises(PolicyDenied):
        pol.check("/etc/passwd")


def test_path_policy_blocks_dot_git(tmp_path: Path) -> None:
    pol = PathPolicy(tmp_path)
    with pytest.raises(PolicyDenied, match="blocked"):
        pol.check(".git/config")


def test_path_policy_blocks_dotenv(tmp_path: Path) -> None:
    with pytest.raises(PolicyDenied):
        PathPolicy(tmp_path).check(".env")


def test_path_policy_rejects_symlink_escape(tmp_path: Path) -> None:
    """Symlinks pointing outside the repo must be rejected after resolve()."""
    outside = tmp_path.parent / "stranger"
    outside.mkdir(exist_ok=True)
    repo = tmp_path / "repo"
    repo.mkdir()
    link = repo / "back"
    link.symlink_to(outside)
    pol = PathPolicy(repo)
    with pytest.raises(PolicyDenied):
        pol.check("back/anything")


def test_path_policy_extra_blocked(tmp_path: Path) -> None:
    pol = PathPolicy(tmp_path, extra_blocked=("custom/",))
    with pytest.raises(PolicyDenied):
        pol.check("custom/file")


# ============================================================================
# CommandPolicy
# ============================================================================

def test_command_policy_blocks_rm_rf_root() -> None:
    cp = CommandPolicy()
    with pytest.raises(PolicyDenied, match="blocked"):
        cp.check(["rm", "-rf", "/"])


def test_command_policy_blocks_git_force_push() -> None:
    cp = CommandPolicy()
    with pytest.raises(PolicyDenied):
        cp.check(["git", "push", "--force", "origin", "main"])


def test_command_policy_allows_safe() -> None:
    CommandPolicy().check(["ls", "-la"])
    CommandPolicy().check(["git", "status"])


def test_command_policy_user_blocked() -> None:
    cp = CommandPolicy([["forbidden", "thing"]])
    with pytest.raises(PolicyDenied):
        cp.check(["forbidden", "thing", "--now"])


def test_command_policy_disable_defaults() -> None:
    cp = CommandPolicy(include_defaults=False)
    cp.check(["rm", "-rf", "/"])           # would normally be blocked


def test_command_policy_empty_argv() -> None:
    with pytest.raises(PolicyDenied, match="empty"):
        CommandPolicy().check([])


# ============================================================================
# RateLimiter
# ============================================================================

def test_rate_limiter_writes_and_bytes(tmp_path: Path) -> None:
    rl = RateLimiter(SafetyConfig(repo_root=str(tmp_path),
                                   max_writes=2, max_total_bytes=100))
    rl.note_write(40)
    rl.note_write(40)
    with pytest.raises(PolicyDenied, match="write cap"):
        rl.note_write(1)


def test_rate_limiter_byte_cap(tmp_path: Path) -> None:
    rl = RateLimiter(SafetyConfig(repo_root=str(tmp_path),
                                   max_writes=10, max_total_bytes=50))
    rl.note_write(40)
    with pytest.raises(PolicyDenied, match="byte cap"):
        rl.note_write(20)


def test_rate_limiter_call_cap(tmp_path: Path) -> None:
    rl = RateLimiter(SafetyConfig(repo_root=str(tmp_path), max_calls=2))
    rl.note_call("a"); rl.note_call("b")
    with pytest.raises(PolicyDenied, match="call cap"):
        rl.note_call("c")


def test_rate_limiter_snapshot(tmp_path: Path) -> None:
    rl = RateLimiter(SafetyConfig(repo_root=str(tmp_path)))
    rl.note_call("write"); rl.note_call("write"); rl.note_call("read")
    rl.note_write(123)
    snap = rl.snapshot()
    assert snap["calls"] == 3 and snap["writes"] == 1 and snap["bytes"] == 123
    assert snap["by_tool"] == {"write": 2, "read": 1}


# ============================================================================
# AuditLog
# ============================================================================

def test_audit_log_writes_jsonl(tmp_path: Path) -> None:
    log = AuditLog(tmp_path / "audit.jsonl")
    log.record("write_file", {"path": "a.py"}, "allow")
    log.record("run_shell", {"argv": ["ls"]}, "deny", "blocked")
    lines = (tmp_path / "audit.jsonl").read_text().splitlines()
    assert len(lines) == 2
    rec = json.loads(lines[1])
    assert rec["tool"] == "run_shell" and rec["decision"] == "deny"
    assert rec["reason"] == "blocked" and isinstance(rec["ts"], (int, float))


def test_audit_log_handles_unserialisable(tmp_path: Path) -> None:
    """Args that aren't JSON-serialisable must be coerced, not crash."""
    log = AuditLog(tmp_path / "audit.jsonl")
    log.record("x", {"obj": object()}, "allow")
    line = (tmp_path / "audit.jsonl").read_text().strip()
    rec = json.loads(line)
    assert isinstance(rec["args"], str)


def test_audit_log_creates_parent_dir(tmp_path: Path) -> None:
    p = tmp_path / "deep" / "nested" / "audit.jsonl"
    AuditLog(p).record("t", {}, "allow")
    assert p.exists()


# ============================================================================
# SafetyGate — new orchestrator surface
# ============================================================================

def _gate(tmp_path: Path, *, mode: Mode = Mode.EDIT, **cfg_kw) -> SafetyGate:
    cfg = SafetyConfig(repo_root=str(tmp_path), **cfg_kw)
    return SafetyGate(PermissionPolicy(mode=mode), IgnoreMatcher([]),
                      tmp_path, cfg=cfg,
                      audit=AuditLog(tmp_path / "audit.jsonl"))


def test_gate_check_write_records_bytes(tmp_path: Path) -> None:
    g = _gate(tmp_path, max_writes=10, max_total_bytes=1000)
    g.check_write("a.txt", 200)
    g.check_write("b.txt", 100)
    assert g.rate.snapshot() == {
        "writes": 2, "bytes": 300, "calls": 0, "by_tool": {}}


def test_gate_check_write_blocks_outside_repo(tmp_path: Path) -> None:
    g = _gate(tmp_path)
    with pytest.raises(PolicyDenied):
        g.check_write("../evil", 1)


def test_gate_check_write_respects_byte_cap(tmp_path: Path) -> None:
    g = _gate(tmp_path, max_total_bytes=100)
    g.check_write("a.txt", 60)
    with pytest.raises(PolicyDenied):
        g.check_write("b.txt", 60)


def test_gate_check_tool_records(tmp_path: Path) -> None:
    g = _gate(tmp_path)
    g.check_tool("run_shell", {"cmd": ["ls"]})
    g.check_tool("run_shell", {"cmd": ["pwd"]})
    snap = g.rate.snapshot()
    assert snap["calls"] == 2 and snap["by_tool"] == {"run_shell": 2}
    lines = (tmp_path / "audit.jsonl").read_text().splitlines()
    assert any(json.loads(l)["tool"] == "run_shell" for l in lines)


def test_gate_audit_records_denies(tmp_path: Path) -> None:
    g = _gate(tmp_path, mode=Mode.READ_ONLY)
    g.check_path("a.txt")    # denied
    lines = (tmp_path / "audit.jsonl").read_text().splitlines()
    rec = json.loads(lines[-1])
    assert rec["decision"] == "deny" and "read_only" in rec["reason"]


def test_gate_command_policy_blocks_argv_pattern(tmp_path: Path) -> None:
    """The new CommandPolicy catches `git push --force` even if the
    PermissionPolicy substring list missed it."""
    g = SafetyGate(
        PermissionPolicy(mode=Mode.EDIT_AND_RUN, deny_commands=()),
        IgnoreMatcher([]), tmp_path,
        cfg=SafetyConfig(repo_root=str(tmp_path)),
        audit=AuditLog(tmp_path / "audit.jsonl"),
    )
    d = g.check_command("git push --force origin main")
    assert d.allow is False and "blocked" in d.reason


def test_gate_default_construction_still_works(tmp_path: Path) -> None:
    """Legacy 3-arg construction must still work without `cfg`."""
    g = SafetyGate(PermissionPolicy(), IgnoreMatcher([]), tmp_path)
    assert g.check_path("a.txt").allow is True
    assert g.repo_root == tmp_path.resolve()
    assert isinstance(g.audit, AuditLog)
