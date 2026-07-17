"""SafetyGate refuses path traversal, denied paths, and bad commands."""
from pathlib import Path

from agent.safety.gate import SafetyGate
from agent.safety.ignore import IgnoreMatcher
from agent.safety.permissions import Mode, PermissionPolicy


def test_read_only_blocks_writes(tmp_path: Path) -> None:
    g = SafetyGate(PermissionPolicy(mode=Mode.READ_ONLY), IgnoreMatcher([]), tmp_path)
    assert g.check_path("a.txt").allow is False


def test_traversal_blocked(tmp_path: Path) -> None:
    g = SafetyGate(PermissionPolicy(), IgnoreMatcher([]), tmp_path)
    assert g.check_path("../evil").allow is False


def test_command_disabled_in_edit_mode(tmp_path: Path) -> None:
    g = SafetyGate(PermissionPolicy(mode=Mode.EDIT), IgnoreMatcher([]), tmp_path)
    assert g.check_command("ls").allow is False


def test_command_allowed_in_edit_and_run(tmp_path: Path) -> None:
    g = SafetyGate(PermissionPolicy(mode=Mode.EDIT_AND_RUN), IgnoreMatcher([]), tmp_path)
    assert g.check_command("ls").allow is True
    assert g.check_command("rm -rf /").allow is False
