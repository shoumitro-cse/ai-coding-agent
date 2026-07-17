"""Tests for Step 10 (AstQueryTool) and Step 11 (ContextBudget.pack)."""
from __future__ import annotations

from pathlib import Path

import pytest

from agent.core.budget import ContextBudget
from agent.llm.base import Message
from agent.tools.ast_query import AstQueryTool


# ---------- AstQueryTool ----------

@pytest.fixture()
def py_file(tmp_path: Path) -> Path:
    src = tmp_path / "sample.py"
    src.write_text(
        "def foo():\n"
        "    return 1\n"
        "\n"
        "class Bar:\n"
        "    def foo(self):\n"
        "        return foo() + self.foo\n"
        "\n"
        "x = foo()\n",
        encoding="utf-8",
    )
    return src


def test_ast_query_list(tmp_path: Path, py_file: Path):
    tool = AstQueryTool(repo_root=tmp_path)
    res = tool.run(path="sample.py", query="list")
    assert res.ok, res.error
    names = {h["name"] for h in res.data["hits"]}
    assert names == {"foo", "Bar"}


def test_ast_query_def(tmp_path: Path, py_file: Path):
    tool = AstQueryTool(repo_root=tmp_path)
    res = tool.run(path="sample.py", query="def:foo")
    assert res.ok
    # Top-level `foo` + method `foo` inside Bar
    kinds = [h["kind"] for h in res.data["hits"]]
    assert kinds.count("FunctionDef") == 2


def test_ast_query_ref(tmp_path: Path, py_file: Path):
    tool = AstQueryTool(repo_root=tmp_path)
    res = tool.run(path="sample.py", query="ref:foo")
    assert res.ok
    # Two call sites + one Attribute access
    assert len(res.data["hits"]) >= 3


def test_ast_query_unknown_verb(tmp_path: Path, py_file: Path):
    tool = AstQueryTool(repo_root=tmp_path)
    res = tool.run(path="sample.py", query="bogus:foo")
    assert not res.ok
    assert "must be" in res.error


def test_ast_query_non_python(tmp_path: Path):
    (tmp_path / "x.txt").write_text("hi", encoding="utf-8")
    tool = AstQueryTool(repo_root=tmp_path)
    res = tool.run(path="x.txt", query="list")
    assert not res.ok
    assert ".py only" in res.error


def test_ast_query_missing_file(tmp_path: Path):
    tool = AstQueryTool(repo_root=tmp_path)
    res = tool.run(path="nope.py", query="list")
    assert not res.ok
    assert "not found" in res.error


# ---------- ContextBudget.pack ----------

def test_pack_keeps_system_and_recent_history():
    budget = ContextBudget(max_tokens=400, reserve=50)
    history = [Message("user", "old"), Message("assistant", "old reply"),
               Message("user", "newer"), Message("assistant", "newest")]
    out = budget.pack(system="SYS", history=history)
    assert out[0].role == "system" and out[0].content == "SYS"
    # Recent turns should appear in original chronological order
    contents = [m.content for m in out[1:]]
    assert contents[-1] == "newest"


def test_pack_drops_oldest_when_oversized():
    budget = ContextBudget(max_tokens=100, reserve=10)
    huge = "x" * 400  # ~100 tokens estimate, blows budget alone
    history = [Message("user", huge), Message("user", "small")]
    out = budget.pack(system="SYS", history=history)
    kept = [m.content for m in out if m.role == "user"]
    assert "small" in kept
    assert huge not in kept


def test_pack_bundles_chunks_into_one_user_message():
    budget = ContextBudget(max_tokens=10_000, reserve=100)
    out = budget.pack(system="SYS", chunks=["chunk-A", "chunk-B"])
    assert out[0].role == "system"
    assert out[-1].role == "user"
    assert "chunk-A" in out[-1].content
    assert "chunk-B" in out[-1].content


def test_pack_never_exceeds_budget():
    budget = ContextBudget(max_tokens=200, reserve=20)
    history = [Message("user", "x" * 200) for _ in range(10)]
    out = budget.pack(system="SYS", history=history, chunks=["y" * 200] * 5)
    total = sum(budget.estimate(m.content or "") for m in out)
    assert total <= 200 - 20
