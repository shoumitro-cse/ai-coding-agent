# 7. Git diff review → show what changed

> **Class contract** (see [README → OOP requirements](README.md#oop-requirements))
>
> | File | Class | Notes |
> |---|---|---|
> | `tools/git_ops.py` | `GitOpsTool(Tool)` | wraps `git diff` / `stash` / `commit` |
> | `review/diff_view.py` | `DiffViewer` | renders via `delta` / `bat` |
> | `review/approval.py` | `Approver` (ABC) + `CliApprover` / `VsCodeApprover` | `__init__(viewer: DiffViewer)`, `.ask(diff) -> Decision` |

Before committing or applying changes, the agent should show a diff so
the user (or the LLM itself) can review.

> Related: [4. Patch editing](04-patch-editing.md), [8. Safety limits](08-safety-limits.md)

```text
Make changes
  ↓
Run git diff
  ↓
Show diff to user / LLM
  ↓
Approve → commit
Reject  → revert
```

## 7.1 Diff helper

```python
import subprocess


class GitDiff:
    """Thin OO wrapper around `git diff` / `git status --porcelain`."""

    def __init__(self, repo_path: str):
        self.repo_path = repo_path

    def diff(self, *, staged: bool = False) -> str:
        cmd = ["git", "diff"]
        if staged:
            cmd.append("--cached")
        return subprocess.run(cmd, cwd=self.repo_path,
                              capture_output=True, text=True).stdout

    def changed_files(self) -> list[str]:
        r = subprocess.run(["git", "status", "--porcelain"],
                           cwd=self.repo_path, capture_output=True, text=True)
        files: list[str] = []
        for line in r.stdout.splitlines():
            # porcelain format: "XY<space>path" (XY = 2 status chars).
            # For renames the path is "old -> new"; keep only the new path.
            path = line[3:].strip()
            if " -> " in path:
                path = path.split(" -> ", 1)[1]
            files.append(path)
        return files
```

Usage:

```python
gd = GitDiff("/path/to/repo")
print(gd.diff())

# Example output:
# diff --git a/image_search.py b/image_search.py
# --- a/image_search.py
# +++ b/image_search.py
# @@ -1,3 +1,3 @@
# -def search_for_images(history, user_query, top_k=5):
# +def search_for_images(history, user_query, top_k=None):
```

## 7.2 Revert if rejected

```python
class GitRevert:
    def __init__(self, repo_path: str):
        self.repo_path = repo_path

    def revert_all(self) -> None:
        subprocess.run(["git", "checkout", "--", "."], cwd=self.repo_path)
```

> Note: `git checkout -- .` discards **all** unstaged changes,
> including any unrelated work in progress. Prefer reverting only the
> paths in `result["touched"]` from [4. Patch editing](04-patch-editing.md).

## Pitfalls

```text
- ANSI codes leaking into log files       → strip when writer is not a TTY
- Diff for a 50k-line generated file      → collapse generated paths to one summary line
- Binary files explode the diff           → detect and emit "<binary, N bytes>"
- LLM "approves" without reading          → always show diff before any apply / commit step
- Reverting touches unrelated WIP         → revert only paths in result["touched"]
- Stale diff after the patch was applied  → re-run `git diff HEAD` post-apply for the audit log
- Large diffs blow the context budget     → fold to per-file stat then expand on request
```

## Coding steps (class-based reference implementation)

**Default = free / offline:** stdlib `difflib.unified_diff` for
in-process diffs + `subprocess` `git diff --color=never` for
working-tree diffs; ANSI rendering uses Rich-style escape codes (no
external dep beyond stdlib + optional `rich`). Paid = none — entirely
local.

Diff review is **four cooperating classes** behind a single
`DiffViewer.show(before, after)` entry point.

### Step 0 — dataclass

```python
@dataclass
class DiffHunk:
    path:     str
    a_start:  int; a_count: int
    b_start:  int; b_count: int
    lines:    list[str]              # +/- prefixed
    is_binary: bool = False

@dataclass
class DiffSummary:
    files_changed: int
    insertions:    int
    deletions:     int
    touched:       list[str]
```

### Step 1 — `GitDiff`

```python
class GitDiff:
    """Wrapper around `git diff` for the working tree."""
    def __init__(self, repo: str): self.repo = repo
    def working_tree(self, paths: list[str] | None = None) -> str: ...
    def staged(self) -> str: ...
```

### Step 2 — `UnifiedDiffer`

```python
class UnifiedDiffer:
    """Pure-Python in-process diff (stdlib difflib)."""
    def diff(self, before: str, after: str, path: str) -> list[DiffHunk]: ...
```

### Step 3 — `DiffRenderer`

```python
class DiffRenderer:
    """ANSI / plain-text renderer with binary + huge-file collapse."""
    def __init__(self, color: bool = True, max_lines_per_file: int = 200):
        self.color, self.cap = color, max_lines_per_file
    def render(self, hunks: list[DiffHunk]) -> str: ...
    def summarise(self, hunks: list[DiffHunk]) -> DiffSummary: ...
```

### Step 4 — `DiffViewer` (orchestrator)

```python
class DiffViewer:
    """Show + summarise diffs; used by ApprovalGate before any apply."""
    def __init__(self, repo: str, *, color: bool = True):
        self._git    = GitDiff(repo)
        self._diff   = UnifiedDiffer()
        self._render = DiffRenderer(color=color)
    def show(self, before: str | None, after: str | None,
             path: str | None = None) -> str: ...
    def show_working_tree(self, paths: list[str] | None = None) -> str: ...
    def summarise(self, hunks: list[DiffHunk]) -> DiffSummary: ...
```

### Step 5 — wire it up

```python
# inside CLI.__init__  (per README §Final composition)
self.diff_viewer = DiffViewer(
    repo  = self._cfg.repo_root,
    color = self._cfg.ui.color,
)
self.approval = ApprovalGate(self.diff_viewer, self.permissions)   # §24
```

### Class-responsibility cheatsheet

| Class           | Owns                              | Swap when                       |
|-----------------|-----------------------------------|---------------------------------|
| `GitDiff`       | Working-tree / staged diffs       | Worktree-based parallel reviews |
| `UnifiedDiffer` | In-memory before/after diff       | tree-sitter semantic diff       |
| `DiffRenderer`  | ANSI + collapse + summarise       | HTML / IDE webview render       |
| `DiffViewer`    | Compose all three                 | Wrap behind HTTP review service |

### Class diagram

```text
        ┌────────────────┐
        │  DiffViewer     │  ── facade
        └─┬───┬────┬───┘
          │   │    │
          ▼   ▼    ▼
   ┌────────┐ ┌────────────┐ ┌─────────────┐
   │ GitDiff │ │UnifiedDiffer│ │ DiffRenderer  │
   │(git CLI)│ │ (difflib)   │ │ (ANSI/plain)  │
   └────────┘ └────────────┘ └─────────────┘

  Legend:  ◇── owns / composes
```

