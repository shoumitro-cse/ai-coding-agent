"""Tests for the repo-wide secret scanner helper."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def _script_path() -> Path:
    return Path(__file__).resolve().parents[2] / "scripts" / "scan_secrets.py"


def test_scan_secrets_reports_matches(tmp_path: Path) -> None:
    secret_file = tmp_path / "notes.md"
    secret = "sk-ant-" + "abcdefghijklmnopqrstuvwxyz"
    secret_file.write_text(f"token={secret}\n")

    result = subprocess.run(
        [sys.executable, str(_script_path()), str(tmp_path)],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 1
    assert "notes.md" in result.stdout
    assert "anthropic_key" in result.stdout


def test_scan_secrets_ignores_generated_dirs(tmp_path: Path) -> None:
    agent_dir = tmp_path / ".agent"
    agent_dir.mkdir()
    (agent_dir / "state.txt").write_text("token=sk-ant-abcdefghijklmnopqrstuv\n")

    result = subprocess.run(
        [sys.executable, str(_script_path()), str(tmp_path)],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
    assert "No secret-like strings found." in result.stdout