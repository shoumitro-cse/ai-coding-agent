"""Tests for plan section 24 — permissions & .agentignore."""
from __future__ import annotations

from pathlib import Path

import pytest

from agent.safety import (
    AgentignoreMatcher, Mode, PermissionDecision, PermissionPolicy,
    PermissionRule, RuleMatcher,
)


# ----- AgentignoreMatcher ------------------------------------------------
def test_agentignore_no_file_visible(tmp_path: Path) -> None:
    m = AgentignoreMatcher(tmp_path)
    assert m.is_visible("any/file.py") is True


def test_agentignore_loads_patterns(tmp_path: Path) -> None:
    (tmp_path / ".agentignore").write_text("secrets/\n*.pem\n")
    m = AgentignoreMatcher(tmp_path)
    assert m.is_visible("secrets/x.txt") is False
    assert m.is_visible("key.pem") is False
    assert m.is_visible("src/app.py") is True


def test_agentignore_skips_blank_and_comments(tmp_path: Path) -> None:
    (tmp_path / ".agentignore").write_text("# comment\n\n*.key\n")
    m = AgentignoreMatcher(tmp_path)
    assert m.patterns == ["*.key"]


def test_agentignore_inline_patterns() -> None:
    m = AgentignoreMatcher(".", patterns=["*.tmp"])
    assert m.is_visible("a.tmp") is False


def test_agentignore_empty_path_visible() -> None:
    m = AgentignoreMatcher(".", patterns=["*"])
    assert m.is_visible("") is True


# ----- PermissionRule / PermissionDecision dataclasses -------------------
def test_permission_rule_defaults() -> None:
    r = PermissionRule()
    assert r.tool == "*" and r.decision == "ask"


def test_permission_decision_defaults() -> None:
    d = PermissionDecision(True)
    assert d.allow is True and d.reason == ""


# ----- RuleMatcher -------------------------------------------------------
def test_rulematcher_no_rules_allows() -> None:
    d = RuleMatcher().match("anything")
    assert d.allow is True


def test_rulematcher_allow_rule() -> None:
    rm = RuleMatcher([PermissionRule(tool="read_file", decision="allow")])
    assert rm.match("read_file").allow is True


def test_rulematcher_deny_rule() -> None:
    rm = RuleMatcher([PermissionRule(tool="run_command", decision="deny")])
    d = rm.match("run_command")
    assert d.allow is False and "deny" in d.reason


def test_rulematcher_ask_blocks_without_auto() -> None:
    rm = RuleMatcher([PermissionRule(tool="apply_patch", decision="ask")])
    assert rm.match("apply_patch").allow is False


def test_rulematcher_ask_allowed_in_auto_mode() -> None:
    fake_now = [1000.0]
    rm = RuleMatcher(
        [PermissionRule(tool="apply_patch", decision="ask")],
        clock=lambda: fake_now[0],
    )
    rm.grant_auto(60)
    assert rm.match("apply_patch").allow is True
    fake_now[0] += 120
    assert rm.match("apply_patch").allow is False


def test_rulematcher_glob_match() -> None:
    rm = RuleMatcher([PermissionRule(tool="apply_*", decision="allow")])
    assert rm.match("apply_patch").allow is True
    assert rm.match("read_file").allow is True       # no rule → default allow


def test_rulematcher_file_glob() -> None:
    rm = RuleMatcher([
        PermissionRule(tool="apply_patch", file_glob=".github/**", decision="deny"),
    ])
    assert rm.match("apply_patch", ".github/workflows/x.yml").allow is False
    assert rm.match("apply_patch", "src/app.py").allow is True


def test_rulematcher_first_match_wins() -> None:
    rm = RuleMatcher([
        PermissionRule(tool="*", file_glob="secrets/**", decision="deny"),
        PermissionRule(tool="*", decision="allow"),
    ])
    assert rm.match("read_file", "secrets/x").allow is False
    assert rm.match("read_file", "src/x.py").allow is True


# ----- PermissionPolicy orchestrator -------------------------------------
def test_policy_legacy_dataclass_construction() -> None:
    p = PermissionPolicy(mode=Mode.READ_ONLY)
    assert p.mode == Mode.READ_ONLY
    assert p.deny_paths   # legacy default still populated


def test_policy_decide_no_rules_allows() -> None:
    assert PermissionPolicy().decide("read_file") is True


def test_policy_decide_respects_deny_rule() -> None:
    p = PermissionPolicy(rules=(
        PermissionRule(tool="run_command", decision="deny"),
    ))
    assert p.decide("run_command") is False


def test_policy_decide_user_override_on_ask() -> None:
    p = PermissionPolicy(rules=(
        PermissionRule(tool="apply_patch", decision="ask"),
    ))
    assert p.decide("apply_patch") is False
    assert p.decide("apply_patch", user_confirmed=True) is True


def test_policy_decide_blocks_invisible_files(tmp_path: Path) -> None:
    (tmp_path / ".agentignore").write_text("secrets/**\n")
    p = PermissionPolicy(repo=str(tmp_path))
    assert p.decide("read_file", "secrets/x.txt") is False
    assert p.decide("read_file", "src/a.py") is True


def test_policy_grant_auto_unlocks_ask() -> None:
    p = PermissionPolicy(rules=(
        PermissionRule(tool="apply_patch", decision="ask"),
    ))
    p.grant_auto(60)
    assert p.decide("apply_patch") is True


def test_policy_keeps_legacy_safetygate_fields() -> None:
    p = PermissionPolicy()
    assert ".git/" in p.deny_paths
    assert "mkfs" in p.deny_commands
