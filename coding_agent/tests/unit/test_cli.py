"""CLI parses argv and supports --dry-run without an LLM call."""
from agent.cli import CLI


def test_help_returns_systemexit_zero(capsys) -> None:
    import pytest
    with pytest.raises(SystemExit) as ex:
        CLI(["--help"])
    assert ex.value.code == 0


def test_dry_run(tmp_path, capsys) -> None:
    rc = CLI(["--dry-run", "-C", str(tmp_path)]).run()
    assert rc == 0
    out = capsys.readouterr().out
    assert "Agent wiring" in out
    assert "ReadFileTool" not in out  # we print class names of ctx, not tool list elements
    assert "tools" in out
