"""patch/apply.py — `PatchApplier`. Legacy `write_file` / `apply_diff` plus §4.11 orchestrator."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from agent.patch.ast_apply import AstApplier
from agent.patch.atomic import AtomicWriter
from agent.patch.audit import AuditLog
from agent.patch.blast import BlastRadius
from agent.patch.config import (
    EditResult,
    FailureClassifier,
    FailureKind,
    PatchConfig,
)
from agent.patch.conflict import ConflictMarkerScanner
from agent.patch.file_style import FileStyleDetector
from agent.patch.formatters import Formatter
from agent.patch.freshness import FreshnessChecker
from agent.patch.gates import GateRunner
from agent.patch.search_replace import SearchReplaceApplier
from agent.patch.transaction import EditTransaction
from agent.patch.unified_diff import UnifiedDiff
from agent.patch.unified_diff_apply import UnifiedDiffApplier
from agent.patch.validator import PatchValidator


@dataclass
class ApplyResult:
    ok:      bool
    touched: list[str] = field(default_factory=list)
    error:   str | None = None


class PatchApplier:
    """Patch application surface.

    Legacy entry points (kept for current tools/CLI):
      • `write_file(rel, content)` — full-file overwrite with backup.
      • `apply_diff(diff_text)`    — unified-diff via system `patch`.

    Plan §4.11 entry point:
      • `apply_edit(edit_text, ...)` — full pipeline:
        validate → freshness → conflict scan → EditTransaction(stash) →
        SR / unified-diff appliers → pre-flight gates → tests →
        commit / rollback → audit log + blast-radius.
    """

    def __init__(self, repo_root: Path, backup_dir: Path,
                 *, cfg: PatchConfig | None = None,
                 test_cmd: list[str] | None = None,
                 sandbox=None,
                 symbol_index=None,
                 format_on_apply: bool = False) -> None:
        self._root = Path(repo_root).resolve()
        self._backup_dir = Path(backup_dir)
        self._backup_dir.mkdir(parents=True, exist_ok=True)

        self.cfg = cfg or PatchConfig()
        self.validator  = PatchValidator(self.cfg, self._root)
        self.fresh      = FreshnessChecker(self._root)
        self.styler     = FileStyleDetector(self._root)
        self.writer     = AtomicWriter(self.styler)
        self.conflicts  = ConflictMarkerScanner()
        self.sr         = SearchReplaceApplier(self.cfg, self._root)
        self.ud         = UnifiedDiffApplier(self._root)
        self.ast        = AstApplier(self._root, symbol_index)
        self.gates      = GateRunner(self._root, test_cmd=test_cmd,
                                     sandbox=sandbox,
                                     timeout_s=self.cfg.test_timeout_s)
        self.classifier = FailureClassifier()
        self.audit      = AuditLog(self._root / self.cfg.audit_path)
        self.blast      = BlastRadius(self._root)
        self.formatter  = Formatter(self._root, enabled=format_on_apply)

    # ---------- §4.17 hook awareness ----------
    def detected_hooks(self) -> list[str]:
        return Formatter.detect_hooks(self._root)

    # ---------- §4.8.3 AST-anchored single-symbol edit ----------
    def replace_symbol(self, fqn: str, new_body: str, *,
                       label: str = "") -> EditResult:
        with EditTransaction(str(self._root), label=label or f"sym-{fqn}") as tx:
            r = self.ast.replace_body(fqn, new_body)
            if not r.get("ok"):
                return EditResult(ok=False,
                                  kind=self.classifier.kind_of(r.get("reason", "")),
                                  msg=r.get("reason"))
            touched = [r["path"]]
            ok, why = self.gates.pre_flight(touched)
            if not ok:
                return EditResult(ok=False,
                                  kind=self.classifier.kind_of(why),
                                  msg=why, touched=touched)
            tx.commit()
        try:
            self.audit.append(self._root, f"<symbol:{fqn}>\n{new_body}\n",
                              touched, label=label)
        except Exception:                                   # noqa: BLE001
            pass
        return EditResult(ok=True, touched=touched,
                          diff=self._git_diff(self._root),
                          blast=self.blast.of())

    # ---------- legacy API ----------
    @staticmethod
    def _git_diff(repo: Path) -> str:
        r = subprocess.run(["git", "--no-pager", "diff", "HEAD"],
                           cwd=str(repo), capture_output=True, text=True)
        return r.stdout

    def _backup(self, rel_path: str) -> None:
        src = self._root / rel_path
        if src.exists():
            dst = self._backup_dir / rel_path
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    def write_file(self, rel_path: str, content: str) -> ApplyResult:
        target = (self._root / rel_path).resolve()
        if self._root not in target.parents and target != self._root:
            return ApplyResult(False, error=f"path escapes root: {rel_path}")
        self._backup(rel_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", dir=target.parent, delete=False, encoding="utf-8") as f:
            f.write(content); tmp = f.name
        Path(tmp).replace(target)
        return ApplyResult(True, [rel_path])

    def apply_diff(self, diff_text: str) -> ApplyResult:
        ud = UnifiedDiff(diff_text)
        files = ud.files()
        for fp in files:
            self._backup(fp.new_path)
        # Use system `patch` if available; gives us proper hunk semantics.
        try:
            r = subprocess.run(
                ["patch", "-p1", "--no-backup-if-mismatch"],
                cwd=self._root, input=diff_text, capture_output=True, text=True, timeout=15,
            )
            if r.returncode != 0:
                return ApplyResult(False, error=f"patch failed: {r.stderr.strip()}")
        except FileNotFoundError:
            return ApplyResult(False, error="`patch` binary not found; provide content+path instead")
        except subprocess.TimeoutExpired:
            return ApplyResult(False, error="patch timed out")
        return ApplyResult(True, [fp.new_path for fp in files])

    # ---------- §4.11 orchestrator ----------
    def apply_edit(self, edit_text: str, *,
                   read_snapshot: dict[str, str] | None = None,
                   permitted_paths: set[str] | None = None,
                   dry_run: bool = False,
                   label: str = "",
                   run_gates: bool = True) -> EditResult:
        snap = read_snapshot or {}

        ok, why = self.validator.run(edit_text, permitted_paths)
        if not ok:
            return EditResult(ok=False,
                              kind=self.classifier.kind_of(why), msg=why)

        ok, why = self.fresh.run(snap)
        if not ok:
            return EditResult(ok=False, kind=FailureKind.FILE_CHANGED, msg=why)

        touched_paths = PatchValidator.parse_touched_paths(edit_text)
        bad = self.conflicts.scan(self._root, touched_paths)
        if bad:
            return EditResult(ok=False,
                              kind=FailureKind.CONFLICT_MARKERS_PRESENT,
                              msg=f"merge-conflict markers in: {', '.join(bad)}")

        with EditTransaction(str(self._root), label=label) as tx:
            results: list[dict] = []

            if SearchReplaceApplier.has_directives(edit_text):
                results.extend(self.sr.run(edit_text))

            if "diff --git" in edit_text:
                r = self.ud.run(edit_text)
                results.append({
                    "ok":     r["ok"],
                    "path":   "<diff>",
                    "reason": r.get("mode") or r.get("stderr") or "diff",
                })

            if not results:
                return EditResult(ok=False, kind=FailureKind.UNKNOWN,
                                  msg="no recognized edit directives")

            if not all(r["ok"] for r in results):
                failed = next(r for r in results if not r["ok"])
                return EditResult(
                    ok=False,
                    kind=self.classifier.kind_of(failed["reason"]),
                    msg=failed["reason"],
                    results=results,
                )

            touched = [r["path"] for r in results
                       if r["ok"] and r["path"] != "<diff>"]

            # §4.14: run project formatters inside the tx so editor
            # format-on-save is a no-op on the next freshness check.
            self.formatter.run(touched)

            if run_gates:
                ok, why = self.gates.pre_flight(touched)
                if not ok:
                    return EditResult(ok=False,
                                      kind=self.classifier.kind_of(why),
                                      msg=why, touched=touched, results=results)
                ok, why = self.gates.tests(touched)
                if not ok:
                    return EditResult(ok=False, kind=FailureKind.TEST_FAILURE,
                                      msg=why, touched=touched, results=results)

            if dry_run:
                return EditResult(ok=True, dry_run=True, touched=touched,
                                  diff=self._git_diff(self._root), results=results)

            tx.commit()

        try:
            self.audit.append(self._root, edit_text, touched, label=label)
        except Exception:                                   # noqa: BLE001
            pass
        return EditResult(ok=True, touched=touched,
                          diff=self._git_diff(self._root),
                          blast=self.blast.of(),
                          results=results)

    def apply_with_retry(self, task: str, *, propose,
                         read_snapshot: dict[str, str] | None = None,
                         permitted_paths: set[str] | None = None,
                         dry_run: bool = False) -> EditResult:
        """`propose(task, last_failure, attempt) -> edit_text`."""
        last: EditResult | None = None
        for attempt in range(1, self.cfg.max_retries + 1):
            edit_text = propose(task, last_failure=last, attempt=attempt)
            r = self.apply_edit(edit_text,
                                read_snapshot=read_snapshot,
                                permitted_paths=permitted_paths,
                                dry_run=dry_run,
                                label=f"attempt-{attempt}")
            r.attempts = attempt
            if r.ok:
                return r
            if self.classifier.is_hard(r.kind or ""):
                return r
            if r.kind == FailureKind.FILE_CHANGED and read_snapshot is not None:
                read_snapshot.clear()
            last = r
        assert last is not None
        last.attempts = self.cfg.max_retries
        return last
