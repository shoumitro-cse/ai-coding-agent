"""tools/edit_tools.py — §4.20 LLM-facing edit tools.

Six thin `Tool` adapters that delegate to `PatchApplier` (§4). Mirrors the
existing pattern of `WriteFileTool` / `ApplyPatchTool`: SafetyGate path
checks happen up-front; Approver previews the change; on_change reindex
hook fires only on success.

Tools:
  * `EditSearchReplaceTool`  (`edit_search_replace`)  — SR pack (§4.2.1)
  * `EditUnifiedDiffTool`    (`edit_unified_diff`)    — unified diff (§4.2.2)
  * `EditSymbolTool`         (`edit_symbol`)          — AST splice (§4.8.3)
  * `RenameSymbolTool`       (`rename_symbol`)        — LSP-backed rename (§19)
  * `CreateFileTool`         (`create_file`)          — strict new-file
  * `DeleteFileTool`         (`delete_file`)          — `git rm`

Run-time state diagram (ASCII):

  Shared edit-tool path — search/replace, unified diff, symbol splice:

      AgentLoop dispatches tool call
          |
          v
      validate required args
          |
          v
      derive touched path(s)
          |
          v
      SafetyGate.check_path(path) for each path
          |
       refused? ──► ToolResult(ok=False, error="safety gate refused...")
          |
          v
      approver attached?
    | yes -> approver.approve(preview, summary)
    |        rejected? -> ToolResult(ok=False, error="user rejected...")
    | no  -> continue
          |
          v
      PatchApplier operation
    - apply_edit(edit_text, dry_run)       for SR pack / unified diff
    - replace_symbol(fqn, new_body)        for symbol splice
          |
          v
      result ok and not dry_run?
    | yes -> fire on_change(touched) best-effort
    | no  -> skip reindex hook
          |
          v
      _EditToolHelpers.result_from_edit(result)
          |
          v
      ToolResult(ok=True, data={touched,diff,blast,kind,dry_run})
      OR ToolResult(ok=False, error=..., data={kind,touched,results})

  Rename path — `rename_symbol`:

      validate fqn + new_name
          |
          v
      LSP client wired and has rename?
    | no  -> ToolResult(ok=False, error="requires an LSP client")
    | yes -> optional approver prompt
          |
          v
      lsp.rename(fqn=fqn, new_name=new_name)
    | exception -> ToolResult(ok=False, error="lsp rename failed...")
    v
      touched = result.touched or []
      fire on_change(touched) best-effort
      return ToolResult(ok=True, data={"touched": touched})

  Create path — `create_file`:

      validate path
      SafetyGate.check_path(path)
      target = applier._root / path
      target exists? -> refuse overwrite; use edit tools instead
      optional approver prompt
      applier.write_file(path, content)
      if ok: fire on_change([path])
      return ToolResult(ok=r.ok, data={"touched": r.touched}, error=r.error)

  Delete path — `delete_file`:

      validate path
      SafetyGate.check_path(path)
      optional approver prompt
      target exists? no -> ToolResult(ok=False, error="file not found")
      subprocess.run(["git", "rm", "-f", "--", path], cwd=repo)
      | git rm succeeds -> continue
      | git rm fails    -> target.unlink() fallback for non-git repos
      fire on_change([path])
      return ToolResult(ok=True, data={"touched": [path]})

Optional / default-constructed collaborators:

  Shared constructor args for edit/create/delete tools
    applier     PatchApplier       required; performs writes / edits
    gate        SafetyGate         required; path permission checks
    approver    Approver|None      optional preview/confirmation gate
    on_change   Callable|None      optional reindex hook, called only after
                   successful non-dry-run changes

  RenameSymbolTool extra arg
    lsp         Any|None           must expose `.rename(fqn, new_name)`;
                   otherwise rename_symbol refuses

  Helper behavior
    _EditToolHelpers.fire(on_change, paths)
    no-op if missing/empty; swallows hook exceptions

    _EditToolHelpers.result_from_edit(result)
    normalizes PatchApplier edit result into ToolResult

Tool-specific operations:
    edit_search_replace  PatchValidator.parse_touched_paths(edit_text)
             -> PatchApplier.apply_edit(...)
    edit_unified_diff    PatchValidator.parse_touched_paths(patch)
             -> PatchApplier.apply_edit(...)
    edit_symbol          fqn path before `::` -> PatchApplier.replace_symbol
    rename_symbol        LSP rename only; no unsafe string-replace fallback
    create_file          strict create; refuses existing files
    delete_file          git rm first, unlink fallback

Return contract:
    All tools return ToolResult. User/safety/input failures are returned as
    ok=False; successful mutations include at least `touched` paths.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Callable

from agent.patch.apply import PatchApplier
from agent.review.approval import Approver
from agent.safety.gate import SafetyGate
from agent.tools.base import Tool, ToolResult


OnChange = Callable[[list[str]], None]


class _EditToolHelpers:
    """Shared static helpers for the §4.20 edit tools."""

    @staticmethod
    def fire(on_change: OnChange | None, paths: list[str]) -> None:
        if on_change is None or not paths:
            return
        try:
            on_change(paths)
        except Exception:                                          # noqa: BLE001
            pass

    @staticmethod
    def result_from_edit(r) -> ToolResult:
        # Print per-block outcome so the user can see why nothing changed
        # (search-not-found / file-missing / search-ambiguous / gate_*).
        _EditToolHelpers._report(r)
        if r.ok:
            return ToolResult(ok=True, data={
                "touched": r.touched,
                "diff":    r.diff,
                "blast":   r.blast,
                "kind":    None,
                "dry_run": r.dry_run,
            })
        return ToolResult(ok=False, error=r.msg or r.kind or "edit failed",
                          data={"kind": r.kind, "touched": r.touched,
                                "results": r.results})

    @staticmethod
    def _report(r) -> None:
        results = getattr(r, "results", None) or []
        if r.ok and r.touched:
            sys.stderr.write(f"edit: wrote {len(r.touched)} file(s): "
                             f"{', '.join(r.touched)}\n")
        elif r.ok:
            sys.stderr.write("edit: ok (no files touched)\n")
        else:
            sys.stderr.write(f"edit: FAILED ({r.kind or 'error'}): "
                             f"{r.msg or 'no message'}\n")
            # On any gate/validator failure the transaction is rolled
            # back, so the `[ok] applied` lines from per-block results
            # are misleading. Make that explicit.
            sys.stderr.write("edit: changes were ROLLED BACK; "
                             "file(s) on disk are unchanged.\n")
        for item in results:
            if not isinstance(item, dict):
                continue
            tag = "ok" if item.get("ok") else "FAIL"
            sys.stderr.write(f"  [{tag}] {item.get('path', '?')}: "
                             f"{item.get('reason', '?')}\n")


# --------------------------- SEARCH/REPLACE ---------------------------

class EditSearchReplaceTool(Tool):
    name = "edit_search_replace"
    schema = {
        "type": "object",
        "description": (
            "Apply one or more SEARCH/REPLACE blocks. Preferred edit format. "
            "Use `*** Edit: <path>` headers + `<<<<<<< SEARCH / ======= / "
            ">>>>>>> REPLACE` blocks. SEARCH must be non-empty. "
            "For new files, use create_file(path, content)."
        ),
        "properties": {
            "edit_text": {"type": "string", "description": "SR edit pack with at least one valid SEARCH/REPLACE block."},
            "dry_run":   {"type": "boolean", "description": "Preview only (rolled back).",
                          "default": False},
        },
        "required": ["edit_text"],
    }

    def __init__(self, applier: PatchApplier, gate: SafetyGate,
                 approver: Approver | None = None,
                 on_change: OnChange | None = None) -> None:
        self._applier = applier
        self._gate = gate
        self._approver = approver
        self._on_change = on_change

    def run(self, edit_text: str = "", dry_run: bool = False) -> ToolResult:
        if not edit_text:
            return ToolResult(ok=False, error="missing `edit_text`")
        # Validators require a trailing newline; LLMs routinely forget.
        if not edit_text.endswith("\n"):
            edit_text += "\n"

        # Path safety up-front (mirrors WriteFileTool).
        from agent.patch.validator import PatchValidator
        touched = PatchValidator.parse_touched_paths(edit_text)
        for p in touched:
            d = self._gate.check_path(p)
            if not d.allow:
                return ToolResult(ok=False, error=f"safety gate refused {p}: {d.reason}")

        # Pre-flight: empty SEARCH blocks and missing files are the most
        # common failure modes when an LLM tries to *create* a file with
        # edit_search_replace. Surface them BEFORE the approver prompt so
        # the user isn't asked to confirm a doomed edit, and so the LLM
        # sees a clear, actionable error in its tool result.
        blocks = list(PatchValidator.EMPTY_SR_BLOCK.finditer(edit_text))
        if not blocks:
            return ToolResult(
                ok=False,
                error=(
                    "invalid edit_search_replace format: expected at least one "
                    "`*** Edit: <path>` block with `<<<<<<< SEARCH`, "
                    "`=======`, and `>>>>>>> REPLACE` markers. Use create_file "
                    "for new files."
                ),
            )
        for m in blocks:
            if not m.group("search").strip():
                return ToolResult(
                    ok=False,
                    error=(
                        "empty SEARCH block: edit_search_replace cannot "
                        "create new files. Use create_file(path, content) "
                        "for new files."
                    ),
                )
        repo_root = Path(self._applier._root)  # noqa: SLF001
        missing = [p for p in touched if not (repo_root / p).exists()]
        if missing:
            return ToolResult(
                ok=False,
                error=(
                    f"file(s) do not exist: {missing}. Use create_file(path, "
                    "content) to create new files, or run_shell to scaffold "
                    "a project/app first."
                ),
            )

        if self._approver and not self._approver.approve(
                edit_text, summary="apply SEARCH/REPLACE pack"):
            return ToolResult(ok=False, error="user rejected the edit")

        r = self._applier.apply_edit(edit_text, dry_run=dry_run)
        if r.ok and not dry_run:
            _EditToolHelpers.fire(self._on_change, r.touched)
        return _EditToolHelpers.result_from_edit(r)


# ----------------------------- unified diff -----------------------------

class EditUnifiedDiffTool(Tool):
    name = "edit_unified_diff"
    schema = {
        "type": "object",
        "description": (
            "Apply a unified diff via the strict\u2192--3way\u2192--reject cascade. "
            "Use for cross-file refactors; prefer `edit_search_replace` otherwise."
        ),
        "properties": {
            "patch":   {"type": "string", "description": "valid unified diff"},
            "dry_run": {"type": "boolean", "default": False},
        },
        "required": ["patch"],
    }

    def __init__(self, applier: PatchApplier, gate: SafetyGate,
                 approver: Approver | None = None,
                 on_change: OnChange | None = None) -> None:
        self._applier = applier
        self._gate = gate
        self._approver = approver
        self._on_change = on_change

    def run(self, patch: str = "", dry_run: bool = False) -> ToolResult:
        if not patch:
            return ToolResult(ok=False, error="missing `patch`")
        if not patch.endswith("\n"):
            patch += "\n"
        from agent.patch.validator import PatchValidator
        touched = PatchValidator.parse_touched_paths(patch)
        for p in touched:
            d = self._gate.check_path(p)
            if not d.allow:
                return ToolResult(ok=False, error=f"safety gate refused {p}: {d.reason}")

        # Pre-flight: refuse diffs that target files which do not exist
        # *and* whose hunks don't look like new-file creations. The
        # underlying applier handles real `diff --git ... /dev/null ->`
        # creations, so we only block the common LLM mistake of editing
        # a file that was never created.
        repo_root = Path(self._applier._root)  # noqa: SLF001
        missing = [p for p in touched if not (repo_root / p).exists()]
        if missing and "--- /dev/null" not in patch:
            return ToolResult(
                ok=False,
                error=(
                    f"file(s) do not exist: {missing}. Use create_file(path, "
                    "content) to create new files, or run_shell to scaffold "
                    "first."
                ),
            )

        if self._approver and not self._approver.approve(patch, summary="apply unified diff"):
            return ToolResult(ok=False, error="user rejected the diff")

        r = self._applier.apply_edit(patch, dry_run=dry_run)
        if r.ok and not dry_run:
            _EditToolHelpers.fire(self._on_change, r.touched)
        return _EditToolHelpers.result_from_edit(r)


# -------------------------- AST-anchored splice --------------------------

class EditSymbolTool(Tool):
    name = "edit_symbol"
    schema = {
        "type": "object",
        "description": (
            "Replace the body of a symbol identified by FQN. "
            "FQN syntax: `<repo-relative .py path>::<dotted.name>` "
            "(e.g. `src/foo.py::Bar.method`)."
        ),
        "properties": {
            "fqn":      {"type": "string"},
            "new_body": {"type": "string"},
        },
        "required": ["fqn", "new_body"],
    }

    def __init__(self, applier: PatchApplier, gate: SafetyGate,
                 approver: Approver | None = None,
                 on_change: OnChange | None = None) -> None:
        self._applier = applier
        self._gate = gate
        self._approver = approver
        self._on_change = on_change

    def run(self, fqn: str = "", new_body: str = "") -> ToolResult:
        if not fqn or not new_body:
            return ToolResult(ok=False, error="missing `fqn` or `new_body`")
        rel = fqn.split("::", 1)[0] if "::" in fqn else fqn
        d = self._gate.check_path(rel)
        if not d.allow:
            return ToolResult(ok=False, error=f"safety gate refused {rel}: {d.reason}")
        if self._approver and not self._approver.approve(
                f"replace body of {fqn}\n\n{new_body}",
                summary=f"edit symbol {fqn}"):
            return ToolResult(ok=False, error="user rejected the edit")

        r = self._applier.replace_symbol(fqn, new_body)
        if r.ok:
            _EditToolHelpers.fire(self._on_change, r.touched)
        return _EditToolHelpers.result_from_edit(r)


# ------------------------------ rename via LSP ------------------------------

class RenameSymbolTool(Tool):
    """Project-wide rename. Defers to an injected LSP client (\u00a719) when
    available; otherwise refuses (string-replace renames are unsafe)."""

    name = "rename_symbol"
    schema = {
        "type": "object",
        "description": (
            "Project-wide rename via LSP. Updates all references. "
            "Refuses when no LSP client is wired."
        ),
        "properties": {
            "fqn":      {"type": "string"},
            "new_name": {"type": "string"},
        },
        "required": ["fqn", "new_name"],
    }

    def __init__(self, applier: PatchApplier, gate: SafetyGate,
                 lsp=None, approver: Approver | None = None,
                 on_change: OnChange | None = None) -> None:
        self._applier = applier
        self._gate = gate
        self._lsp = lsp
        self._approver = approver
        self._on_change = on_change

    def run(self, fqn: str = "", new_name: str = "") -> ToolResult:
        if not fqn or not new_name:
            return ToolResult(ok=False, error="missing `fqn` or `new_name`")
        if self._lsp is None or not hasattr(self._lsp, "rename"):
            return ToolResult(
                ok=False,
                error="rename_symbol requires an LSP client (\u00a719); none wired",
            )
        if self._approver and not self._approver.approve(
                f"rename {fqn} \u2192 {new_name}",
                summary=f"LSP rename {fqn}"):
            return ToolResult(ok=False, error="user rejected the rename")
        try:
            r = self._lsp.rename(fqn=fqn, new_name=new_name)
        except Exception as e:                                  # noqa: BLE001
            return ToolResult(ok=False, error=f"lsp rename failed: {e}")
        touched = list(getattr(r, "touched", []) or [])
        _EditToolHelpers.fire(self._on_change, touched)
        return ToolResult(ok=True, data={"touched": touched})


# --------------------------- create / delete file ---------------------------

class CreateFileTool(Tool):
    name = "create_file"
    schema = {
        "type": "object",
        "description": "Create a new file. Refuses if the path already exists.",
        "properties": {
            "path":    {"type": "string"},
            "content": {"type": "string"},
        },
        "required": ["path", "content"],
    }

    def __init__(self, applier: PatchApplier, gate: SafetyGate,
                 approver: Approver | None = None,
                 on_change: OnChange | None = None) -> None:
        self._applier = applier
        self._gate = gate
        self._approver = approver
        self._on_change = on_change

    def run(self, path: str = "", content: str = "") -> ToolResult:
        if not path:
            return ToolResult(ok=False, error="missing `path`")
        d = self._gate.check_path(path)
        if not d.allow:
            return ToolResult(ok=False, error=f"safety gate refused: {d.reason}")
        # Refuse on overwrite \u2014 \u00a74.20 contract.
        target = Path(self._applier._root) / path                 # noqa: SLF001
        if target.exists():
            return ToolResult(ok=False, error=f"file exists: {path} (use edit tools)")
        if self._approver and not self._approver.approve(
                f"(new file: {path}, {len(content)} bytes)\n",
                summary=f"create {path}"):
            return ToolResult(ok=False, error="user rejected the create")
        r = self._applier.write_file(path, content)
        if r.ok:
            _EditToolHelpers.fire(self._on_change, [path])
        return ToolResult(ok=r.ok, data={"touched": r.touched}, error=r.error)


class DeleteFileTool(Tool):
    name = "delete_file"
    schema = {
        "type": "object",
        "description": "Delete a tracked file via `git rm`.",
        "properties": {
            "path": {"type": "string"},
        },
        "required": ["path"],
    }

    def __init__(self, applier: PatchApplier, gate: SafetyGate,
                 approver: Approver | None = None,
                 on_change: OnChange | None = None) -> None:
        self._applier = applier
        self._gate = gate
        self._approver = approver
        self._on_change = on_change

    def run(self, path: str = "") -> ToolResult:
        if not path:
            return ToolResult(ok=False, error="missing `path`")
        d = self._gate.check_path(path)
        if not d.allow:
            return ToolResult(ok=False, error=f"safety gate refused: {d.reason}")
        if self._approver and not self._approver.approve(
                f"delete {path}\n", summary=f"delete {path}"):
            return ToolResult(ok=False, error="user rejected the delete")
        repo = Path(self._applier._root)                          # noqa: SLF001
        target = repo / path
        if not target.exists():
            return ToolResult(ok=False, error=f"file not found: {path}")
        r = subprocess.run(["git", "rm", "-f", "--", path],
                           cwd=str(repo), capture_output=True, text=True)
        if r.returncode != 0:
            # Fall back to plain unlink for non-git repos.
            try:
                target.unlink()
            except OSError as e:
                return ToolResult(ok=False, error=f"delete failed: {e}")
        _EditToolHelpers.fire(self._on_change, [path])
        return ToolResult(ok=True, data={"touched": [path]})
