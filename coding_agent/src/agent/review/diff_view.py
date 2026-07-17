"""review/diff_view.py — `DiffViewer` orchestrator (plan §7 step 4).

Composes :class:`GitDiff`, :class:`UnifiedDiffer`, and
:class:`DiffRenderer` behind a single facade so :class:`ApprovalGate`
(`§24`) and the CLI only ever talk to one object.

Backwards-compatible: legacy callers used ``DiffViewer()`` followed by
``viewer.render(diff_text)`` to colourise an already-formatted unified
diff. That path still works (delegated to ``DiffRenderer.render_text``);
the new path is ``DiffViewer.show(before, after, path)`` which returns a
fully rendered, capped string for in-memory pairs, and
``DiffViewer.show_working_tree(paths)`` for live repos.

Run-time state diagram (ASCII):

  Construction path — `DiffViewer(repo=None, color=True, max_lines_per_file=200)`:

      DiffViewer(...)
            |
            v
      +--------------------------+
      | _repo = Path(repo)       |
      |         or None          |
      +------------+-------------+
                   |
        +----------+----------+
        | repo provided?      |
        +----------+----------+
             yes             no
              |              |
              v              v
        _git = GitDiff   _git = None
              |              |
              +------+-------+
                     |
                     v
      +--------------------------+
      | _differ = UnifiedDiffer()|
      | _renderer = DiffRenderer |
      |   color=color            |
      |   max_lines_per_file=... |
      +--------------------------+

  In-memory diff path — `show(before, after, path)`:

      before/after strings
              |
              v
      _differ.diff(before, after, path)
              |
              v
      list[DiffHunk]
              |
              v
      _renderer.render(hunks)
              |
              v
      rendered colored/capped unified diff string

  Working-tree git path — `show_working_tree(paths)` / `show_staged()`:

      method call
          |
          v
      +--------------------------+
      | _git is None?            |
      +------------+-------------+
          yes      | no
           |       v
           |   _git.working_tree(paths)
           |   or _git.staged()
           |       |
           |       v
           |   _renderer.render_text(diff_text)
           |       |
           |       v
           |   rendered diff string
           v
      raise RuntimeError("constructed without repo path")

  Raw / summary / legacy paths:

      diff(before, after, path)      -> _differ.diff(...) -> list[DiffHunk]
      summarise(hunks)              -> _renderer.summarise(hunks)
      render(already_unified_text)  -> _renderer.render_text(diff_text)

Optional / default-constructed collaborators:

  Constructor args
    repo                str|Path|None = None  enables GitDiff methods
    color               bool = True           ANSI/color rendering toggle
    max_lines_per_file  int = 200             per-file display cap

  Built internally
    _repo       Path|None             normalized repo path
    _git        GitDiff|None          only built when repo is provided
    _differ     UnifiedDiffer         always default-constructed
    _renderer   DiffRenderer          always default-constructed with
                                      color/max_lines_per_file

Public return shapes:
    show(...)              str
    show_working_tree(...) str
    show_staged()          str
    diff(...)              list[DiffHunk]
    summarise(...)         DiffSummary
    render(...)            str  (legacy compatibility path)
"""
from __future__ import annotations

from pathlib import Path

from agent.review.diff_renderer import DiffRenderer
from agent.review.git_diff import GitDiff
from agent.review.types import DiffHunk, DiffSummary
from agent.review.unified_differ import UnifiedDiffer


class DiffViewer:
    """Show + summarise diffs; used by ApprovalGate before any apply."""

    def __init__(self, repo: str | Path | None = None, *,
                 color: bool = True,
                 max_lines_per_file: int = 200) -> None:
        self._repo = Path(repo) if repo is not None else None
        self._git: GitDiff | None = (
            GitDiff(self._repo) if self._repo is not None else None
        )
        self._differ = UnifiedDiffer()
        self._renderer = DiffRenderer(color=color,
                                      max_lines_per_file=max_lines_per_file)

    # -- new API -------------------------------------------------------

    def show(self, before: str | None, after: str | None,
             path: str = "<text>") -> str:
        """Render an in-memory before/after pair as a coloured diff."""
        hunks = self._differ.diff(before, after, path)
        return self._renderer.render(hunks)

    def show_working_tree(self, paths: list[str] | None = None) -> str:
        """Render `git diff` for the repo's working tree."""
        if self._git is None:
            raise RuntimeError("DiffViewer was constructed without a repo path")
        return self._renderer.render_text(self._git.working_tree(paths))

    def show_staged(self) -> str:
        if self._git is None:
            raise RuntimeError("DiffViewer was constructed without a repo path")
        return self._renderer.render_text(self._git.staged())

    def diff(self, before: str | None, after: str | None,
             path: str = "<text>") -> list[DiffHunk]:
        """Expose raw hunks (e.g. for ApprovalGate to summarise + display)."""
        return self._differ.diff(before, after, path)

    def summarise(self, hunks: list[DiffHunk]) -> DiffSummary:
        return self._renderer.summarise(hunks)

    # -- legacy API (back-compat) -------------------------------------

    def render(self, diff_text: str) -> str:
        """Colourise an already-formatted unified-diff string.

        Preserved so existing callers (`CliApprover`, `cli.py`) keep
        working unchanged.
        """
        return self._renderer.render_text(diff_text)
