"""tests/unit/test_review_step7.py — plan §7 unit tests.

Covers `DiffHunk` / `DiffSummary`, `UnifiedDiffer`, `DiffRenderer`,
`GitDiff`, the `DiffViewer` orchestrator (new + legacy API), and the
upgraded `GitOpsTool` diff/stash/commit + flag denylist.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from agent.review import (
    DiffHunk, DiffRenderer, DiffSummary, DiffViewer, GitDiff, UnifiedDiffer,
)
from agent.tools.git_ops import GitOpsTool


# ============================================================================
# helpers
# ============================================================================

def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True,
                   capture_output=True, text=True)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    r = tmp_path / "repo"
    r.mkdir()
    _git(r, "init", "-q")
    _git(r, "config", "user.email", "t@t.io")
    _git(r, "config", "user.name", "t")
    (r / "a.py").write_text("def f():\n    return 1\n")
    _git(r, "add", "-A")
    _git(r, "commit", "-q", "-m", "init")
    return r


# ============================================================================
# UnifiedDiffer
# ============================================================================

def test_unified_differ_basic_change() -> None:
    d = UnifiedDiffer()
    hunks = d.diff("a\nb\nc\n", "a\nB\nc\n", "x.txt")
    assert len(hunks) == 1
    h = hunks[0]
    assert h.path == "x.txt"
    assert any(ln.startswith("-b") for ln in h.lines)
    assert any(ln.startswith("+B") for ln in h.lines)
    assert h.is_binary is False


def test_unified_differ_no_change_yields_no_hunks() -> None:
    assert UnifiedDiffer().diff("same\n", "same\n", "x") == []


def test_unified_differ_handles_none_inputs() -> None:
    hunks = UnifiedDiffer().diff(None, "new\n", "new.txt")
    assert hunks and any(ln.startswith("+new") for ln in hunks[0].lines)


def test_unified_differ_detects_binary() -> None:
    hunks = UnifiedDiffer().diff("\x00\x01", "\x00\x02", "blob.bin")
    assert hunks and hunks[0].is_binary is True


def test_unified_differ_parses_hunk_header() -> None:
    before = "\n".join(f"line{i}" for i in range(1, 11)) + "\n"
    after  = "\n".join(f"line{i}" if i != 5 else "LINE5"
                       for i in range(1, 11)) + "\n"
    h = UnifiedDiffer(context=2).diff(before, after, "f")[0]
    # context=2 ⇒ counts include surrounding lines.
    assert h.a_start > 0 and h.b_start > 0
    assert h.a_count >= 3 and h.b_count >= 3


# ============================================================================
# DiffRenderer
# ============================================================================

def test_renderer_summarise_counts_inserts_deletes() -> None:
    hunks = UnifiedDiffer().diff("a\nb\nc\n", "a\nB\nc\nd\n", "f")
    s = DiffRenderer().summarise(hunks)
    assert isinstance(s, DiffSummary)
    assert s.files_changed == 1 and s.touched == ["f"]
    assert s.insertions == 2 and s.deletions == 1


def test_renderer_color_escapes_present() -> None:
    hunks = UnifiedDiffer().diff("a\n", "b\n", "f")
    out = DiffRenderer(color=True).render(hunks)
    assert "\033[31m" in out and "\033[32m" in out


def test_renderer_no_color_is_plain() -> None:
    hunks = UnifiedDiffer().diff("a\n", "b\n", "f")
    out = DiffRenderer(color=False).render(hunks)
    assert "\033[" not in out


def test_renderer_caps_huge_files() -> None:
    big_a = "\n".join(f"x{i}" for i in range(1000)) + "\n"
    big_b = "\n".join(f"y{i}" for i in range(1000)) + "\n"
    hunks = UnifiedDiffer().diff(big_a, big_b, "huge")
    out = DiffRenderer(color=False, max_lines_per_file=50).render(hunks)
    assert "more lines truncated" in out


def test_renderer_collapses_binary() -> None:
    hunks = [DiffHunk("blob.bin", 0, 0, 0, 0, [], is_binary=True)]
    assert "<binary file: blob.bin>" in DiffRenderer(color=False).render(hunks)


def test_renderer_render_text_legacy() -> None:
    out = DiffRenderer(color=True).render_text("+added\n-removed\n@@ hi @@\n")
    assert "\033[32m+added" in out and "\033[31m-removed" in out


# ============================================================================
# GitDiff
# ============================================================================

def test_git_diff_working_tree(repo: Path) -> None:
    (repo / "a.py").write_text("def f():\n    return 2\n")
    out = GitDiff(repo).working_tree()
    assert "a.py" in out and "+    return 2" in out


def test_git_diff_staged(repo: Path) -> None:
    (repo / "a.py").write_text("def f():\n    return 2\n")
    _git(repo, "add", "a.py")
    out = GitDiff(repo).staged()
    assert "+    return 2" in out


def test_git_diff_changed_files(repo: Path) -> None:
    (repo / "a.py").write_text("def f():\n    return 9\n")
    (repo / "new.py").write_text("# new\n")
    files = set(GitDiff(repo).changed_files())
    assert {"a.py", "new.py"} <= files


def test_git_diff_missing_repo_returns_empty(tmp_path: Path) -> None:
    """Bad repo path must not raise; should return empty string."""
    assert GitDiff(tmp_path / "nope").working_tree() == ""


# ============================================================================
# DiffViewer (orchestrator + back-compat)
# ============================================================================

def test_viewer_show_in_memory_pair() -> None:
    v = DiffViewer(color=False)
    out = v.show("hello\n", "HELLO\n", path="g.txt")
    assert "g.txt" in out and "+HELLO" in out and "-hello" in out


def test_viewer_show_working_tree(repo: Path) -> None:
    (repo / "a.py").write_text("def f():\n    return 7\n")
    out = DiffViewer(repo, color=False).show_working_tree()
    assert "a.py" in out and "return 7" in out


def test_viewer_show_working_tree_requires_repo() -> None:
    with pytest.raises(RuntimeError, match="without a repo"):
        DiffViewer().show_working_tree()


def test_viewer_summarise_via_facade() -> None:
    v = DiffViewer(color=False)
    s = v.summarise(v.diff("a\n", "b\n", "f"))
    assert s.insertions == 1 and s.deletions == 1


def test_viewer_legacy_render_still_works() -> None:
    """Existing call sites use `DiffViewer().render(diff_text)`."""
    v = DiffViewer()
    out = v.render("+x\n-y\n")
    assert "\033[32m+x" in out and "\033[31m-y" in out


# ============================================================================
# GitOpsTool — upgraded diff/stash/commit + denylist
# ============================================================================

def test_git_ops_tool_diff_helper(repo: Path) -> None:
    (repo / "a.py").write_text("def f():\n    return 5\n")
    res = GitOpsTool(repo).diff()
    assert res.ok and "+    return 5" in res.data["stdout"]


def test_git_ops_tool_commit_path(repo: Path) -> None:
    (repo / "a.py").write_text("def f():\n    return 8\n")
    tool = GitOpsTool(repo)
    res = tool.commit("bump return value", paths=["a.py"])
    assert res.ok, res.error
    log = subprocess.run(["git", "log", "-1", "--pretty=%s"],
                         cwd=repo, capture_output=True, text=True)
    assert "bump return value" in log.stdout


def test_git_ops_tool_stash_roundtrip(repo: Path) -> None:
    (repo / "a.py").write_text("def f():\n    return 3\n")
    res = GitOpsTool(repo).stash("wip")
    assert res.ok, res.error
    # Working tree clean again.
    status = subprocess.run(["git", "status", "--porcelain"],
                            cwd=repo, capture_output=True, text=True).stdout
    assert status.strip() == ""


def test_git_ops_tool_rejects_unsafe_subcommand(repo: Path) -> None:
    res = GitOpsTool(repo).run(["push", "origin", "main"])
    assert not res.ok and "allow-list" in (res.error or "")


def test_git_ops_tool_rejects_dangerous_flag(repo: Path) -> None:
    res = GitOpsTool(repo).run(["checkout", "--force", "main"])
    assert not res.ok and "rejected flags" in (res.error or "")


def test_git_ops_tool_empty_args(repo: Path) -> None:
    res = GitOpsTool(repo).run([])
    assert not res.ok and "missing subcommand" in (res.error or "")


def test_git_ops_tool_run_status(repo: Path) -> None:
    res = GitOpsTool(repo).run(["status", "--porcelain"])
    assert res.ok and isinstance(res.data["stdout"], str)
