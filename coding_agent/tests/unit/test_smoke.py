"""Smoke tests: package imports, ToolRegistry dispatches, ReadFileTool reads."""
from pathlib import Path

import pytest

from agent.tools.base import Tool, ToolResult
from agent.tools.read_file import ReadFileTool
from agent.tools.registry import ToolRegistry


def test_package_imports() -> None:
    import agent  # noqa: F401
    from agent.cli import CLI  # noqa: F401


def test_registry_dispatch(tmp_path: Path) -> None:
    (tmp_path / "hello.txt").write_text("hi")
    reg = ToolRegistry([ReadFileTool(tmp_path)])
    res = reg.dispatch("read_file", {"path": "hello.txt"})
    assert res.ok is True
    assert res.data["content"] == "hi"


def test_path_traversal_rejected(tmp_path: Path) -> None:
    reg = ToolRegistry([ReadFileTool(tmp_path)])
    res = reg.dispatch("read_file", {"path": "../etc/passwd"})
    assert res.ok is False


def test_dup_tool_name_raises(tmp_path: Path) -> None:
    class Dup(Tool):
        name = "read_file"; schema = {}
        def run(self, **_): return ToolResult(ok=True)
    with pytest.raises(ValueError):
        ToolRegistry([ReadFileTool(tmp_path), Dup()])
