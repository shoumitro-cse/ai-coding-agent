# 4. Patch editing → safe diffs, not whole-file rewrites

> **Class contract** (see [README → OOP requirements](README.md#oop-requirements))
>
> | File | Class | Notes |
> |---|---|---|
> | `patch/config.py` | `PatchConfig`, `EditResult`, `FailureKind`, `FailureClassifier` | dataclasses + classifier (no free helpers) |
> | `patch/validator.py` | `PatchValidator` | static path / size / lockfile guards (§4.3) |
> | `patch/freshness.py` | `FreshnessChecker` | sha-snapshot drift gate (§4.4) |
> | `patch/file_style.py` | `FileStyle`, `FileStyleDetector` | per-file CRLF / BOM / encoding (§4.5) |
> | `patch/atomic.py` | `AtomicWriter` | tmp + `os.replace` + chmod restore (§4.6) |
> | `patch/transaction.py` | `EditTransaction` | git-stash transactional rollback (§4.7) |
> | `patch/conflict.py` | `ConflictMarkerScanner` | refuse files with `<<<<<<<` markers |
> | `patch/search_replace.py` | `SearchReplaceApplier` | strict + fuzzy + idempotent (§4.8.1, §4.15, §4.16) |
> | `patch/unified_diff.py` | `UnifiedDiffApplier` | strict → 3way → reject cascade (§4.8.2) |
> | `patch/ast_apply.py` | `AstApplier` | symbol-anchored body splice (§4.8.3) |
> | `patch/gates.py` | `GateRunner` | syntax → lint → type → tests (§4.9) |
> | `patch/audit.py` | `AuditLog` | append-only `edits.jsonl` (§4.13) |
> | `patch/formatters.py` | `Formatter` | format-on-save coop + hook detection (§4.14, §4.17) |
> | `patch/blast.py` | `BlastRadius` | `git diff --shortstat` summary (§4.18) |
> | `patch/apply.py` | `PatchApplier` | orchestrator + `apply_with_retry` |
> | `patch/revert.py` | `StashRevert` | stash-based undo |
> | `tools/write_file.py` | `WriteFileTool(Tool)` | `__init__(applier, gate, indexer)` |
>
> **OOP rule #6**: no free helpers in the public namespace. Everything
> is a `@staticmethod` / `@classmethod` / instance method on the
> owning class. The module-level constants (`FORBIDDEN_PARTS`,
> `LOCKFILE_NAMES`, `WIN_RESERVED`, `FORBIDDEN_GLOBS`, `HARD_FAILS`)
> stay because they are policy data, not behavior.

Patch editing means the agent produces a **small, targeted edit** and
applies it atomically — instead of rewriting whole files. Edits stay
minimal, reviewable, easy to revert, and (when they break tests) easy
to feed back into the LLM as structured error context.

This is the surface where every other component pays off — bad
patches turn world-class indexing, retrieval, and AST work into
silent regressions. The four failure modes that destroy production
agents:

1. **Line-number drift** — the LLM patches against a stale view of
   the file → `git apply` fails or, worse, succeeds on the wrong lines.
2. **Whitespace / line-ending corruption** — CRLF↔LF, tabs↔spaces,
   trailing-space stripping, BOM loss → the diff "applies" but
   silently changes 200 unrelated lines.
3. **Partial multi-file failure** — 3 of 5 files patched, then a
   crash leaves the repo in a half-edited state.
4. **No semantic gate** — the patch applies but breaks the parser /
   types / tests, and the agent moves on without noticing.

Top-tier coding agents (Aider, Cursor, Cody, Anthropic's
`str_replace_editor`, OpenAI Codex CLI, Continue) converge on the
same answer: **search/replace blocks** (or AST-anchored edits) as the
primary format, **unified diff** as the fallback for cross-file
refactors, and a **transactional applier** with `git stash` rollback
+ multi-stage gates (syntax → type → lint → test).

> Related: [3. AST parsing](03-ast-parsing.md), [11. Sandbox](11-sandbox.md), [13. Diff review](13-diff-review.md), [14. Permissions](14-permissions.md), [16. Resilience](16-resilience.md), [20. Persistence](20-persistence.md), [24. Permissions](24-permissions.md)

```text
LLM proposes edit
  │   (preferred: SEARCH/REPLACE block, OR AST-anchored, OR unified diff)
  ▼
┌──────────────────────────────────────────────────────────────────┐
│ STAGE 0  Parse + classify edit format                            │
│          • detect: search_replace | unified_diff | symbol_edit   │
│          • normalize line endings, BOM, trailing-newline policy  │
└─────────────────────────────┬────────────────────────────────────┘
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│ STAGE 1  Static validation                                       │
│          • path exists, inside repo, not gitignored, not lock    │
│          • size sane, file-mtime matches the LLM's read snapshot │
│          • SEARCH block matches exactly once (idempotency check) │
└─────────────────────────────┬────────────────────────────────────┘
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│ STAGE 2  Stash + sandbox                                         │
│          • `git stash --include-untracked --keep-index` snapshot │
│          • record stash ref for rollback                         │
└─────────────────────────────┬────────────────────────────────────┘
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│ STAGE 3  Apply (transactional, all-or-nothing)                   │
│          • dry-run first (`git apply --check` / search match)    │
│          • atomic write per file (tmp + os.replace)              │
│          • on any failure → restore from stash                   │
└─────────────────────────────┬────────────────────────────────────┘
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│ STAGE 4  Pre-flight gates (cheap → expensive, fail fast)         │
│          1. tree-sitter / ast.parse  → would_introduce_errors?   │
│          2. linter   (ruff / eslint --fix-dry / golangci-lint)   │
│          3. typechecker (mypy / tsc --noEmit / pyright)          │
│          4. test runner inside sandbox (§11)                     │
│          ANY failure → restore stash, return structured error    │
└─────────────────────────────┬────────────────────────────────────┘
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│ STAGE 5  Reindex + log + diff for review                         │
│          • call reindex_changed (§1.9)                           │
│          • append to edit-transcript audit log                   │
│          • render unified diff for §13 diff review               │
└──────────────────────────────────────────────────────────────────┘
```

## 4.1 Why a diff (not a full file rewrite)

| Property | Whole-file | Unified diff | SEARCH/REPLACE | AST-anchored |
|---|---|---|---|---|
| Token cost | huge | small | small | tiny |
| LLM hallucinates other lines | **yes** | no | no | no |
| Line-number drift breaks it | n/a | **yes** | no | no |
| Easy to revert | force-write | reverse patch | requires diff | requires diff |
| Reviewable | no | **yes** | **yes** | **yes** |
| Cross-file | yes | **yes** | one-by-one | one-by-one |
| Tolerates concurrent edits | no | sometimes | **yes** (exact-match) | **yes** |

The default is **SEARCH/REPLACE** (Aider's biggest insight: line
numbers are unreliable, but a verbatim chunk of code is unique). Fall
back to **unified diff** for >3-file refactors and **AST-anchored**
("replace the body of `UserRepo.find_by_id`") when the [§3
SymbolIndex](03-ast-parsing.md) can identify the target unambiguously.

## 4.2 Edit formats — the LLM contract

### 4.2.1 SEARCH/REPLACE (preferred)

The LLM emits one or more blocks. Each block targets a single file.

```text
*** Edit: src/image_search.py
<<<<<<< SEARCH
def search_for_images(history, user_query, top_k=5):
    results = vector_search(user_query, limit=top_k)
    return results
=======
def search_for_images(history, user_query, top_k=None):
    if top_k is None:
        results = vector_search(user_query)
    else:
        results = vector_search(user_query, limit=top_k)
    return results
>>>>>>> REPLACE
```

**Rules baked into the system prompt** (this exact wording matters —
copy it):

```text
- Use `*** Edit: <repo-relative path>` as the file header.
- The SEARCH block must appear EXACTLY ONCE in the current file
  (verbatim, including whitespace and the same line endings).
- If your edit touches a region that may not be unique, expand the
  SEARCH block to include 3+ surrounding lines until it is unique.
- Never emit a SEARCH block you have not just read.
- One block = one contiguous edit. Multiple blocks per file allowed.
- For new files, emit `*** New: <path>` and a single `>>>>>>> REPLACE`
  block (no SEARCH).
- For deleted files, emit `*** Delete: <path>` (no blocks).
- For renames, emit `*** Rename: <old> -> <new>` then optional edits.
```

### 4.2.2 Unified diff (cross-file)

Standard `diff --git` with proper hunk ranges. Required only when the
edit spans many files or is itself a refactor (e.g., extracted from a
patch file).

```diff
diff --git a/src/image_search.py b/src/image_search.py
--- a/src/image_search.py
+++ b/src/image_search.py
@@ -38,7 +38,10 @@
     # build a query vector and look up nearest chunks
-def search_for_images(history, user_query, top_k=5):
-    results = vector_search(user_query, limit=top_k)
+def search_for_images(history, user_query, top_k=None):
+    if top_k is None:
+        results = vector_search(user_query)
+    else:
+        results = vector_search(user_query, limit=top_k)
     return results
```

### 4.2.3 AST-anchored (zero-drift)

Resolves to a `Symbol` from [§3.9](03-ast-parsing.md), so line
numbers don't matter at all.

```json
{
  "kind": "replace_symbol_body",
  "fqn":  "image_search.search_for_images",
  "new_body": "if top_k is None:\n    results = vector_search(user_query)\nelse:\n    results = vector_search(user_query, limit=top_k)\nreturn results"
}
```

Other operations: `prepend_to_symbol`, `append_to_symbol`,
`insert_before_symbol`, `insert_after_symbol`, `delete_symbol`,
`rename_symbol` (LSP-backed via [§19](19-lsp.md) so all references
update).

## 4.3 Static validation

Reject obviously-bad patches before any disk write. All behavior lives
on `PatchValidator`; only policy constants stay at module scope.

```python
import re, fnmatch
from pathlib import Path

LOCKFILE_NAMES = {
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml",
    "poetry.lock", "Pipfile.lock", "uv.lock", "Cargo.lock",
    "go.sum", "composer.lock", "Gemfile.lock",
}

# Path components / globs the agent must NEVER edit, even if the LLM
# thinks it should. Stronger than .gitignore — these are policy, not
# preference. Keep aligned with [§24 Permissions](24-permissions.md).
FORBIDDEN_PARTS = {".git", ".github/workflows", ".gitlab", ".circleci",
                   "node_modules", "vendor", "dist", "build", ".venv"}
FORBIDDEN_GLOBS = (".env", ".env.*", "*.pem", "*.key", "id_rsa*",
                   "*.p12", "*.pfx", "*.crt", "*.cer")

# Windows reserved filenames — refused outright (legal on POSIX, lethal on NTFS).
WIN_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                *(f"LPT{i}" for i in range(1, 10))}

MAX_PATCH_BYTES   = 1_000_000        # refuse pathological 1 MB+ patches
MAX_FILES_PER_PATCH = 50


class PatchValidator:
    """Static guards run before any disk write."""

    DIFF_HEADER  = re.compile(r"^diff --git a/(.+?) b/(.+?)$", re.M)
    SR_HEADER    = re.compile(r"^\*\*\* (Edit|New|Delete|Rename): (.+?)$", re.M)
    EMPTY_SR_BLOCK = re.compile(
        r"<<<<<<< SEARCH\s*\n\s*=======", re.M)

    def __init__(self, cfg: "PatchConfig", repo: Path):
        self.cfg, self.repo = cfg, Path(repo).resolve()

    @classmethod
    def parse_touched_paths(cls, patch_text: str) -> list[str]:
        paths = {m.group(2) for m in cls.DIFF_HEADER.finditer(patch_text)}
        paths |= {m.group(2).split(" -> ")[-1].strip()
                  for m in cls.SR_HEADER.finditer(patch_text)}
        return sorted(paths)

    @staticmethod
    def _is_under(child: Path, parent: Path) -> bool:
        """Symlink-safe containment check."""
        try:
            child.resolve().relative_to(parent.resolve())
            return True
        except ValueError:
            return False

    def run(self, edit_text: str,
            permitted_paths: set[str] | None = None) -> tuple[bool, str]:
        if not edit_text.endswith("\n"):
            return False, "patch must end with newline"
        if len(edit_text.encode("utf-8")) > self.cfg.max_patch_bytes:
            return False, f"patch exceeds {self.cfg.max_patch_bytes} bytes"

        paths = self.parse_touched_paths(edit_text)
        if not paths:
            return False, "no edit headers found"
        if len(paths) > self.cfg.max_files_per_patch:
            return False, (f"patch touches {len(paths)} files "
                           f"(max {self.cfg.max_files_per_patch})")

        for p in paths:
            target = self.repo / p
            if not self._is_under(target, self.repo):
                return False, f"path escapes repo: {p}"
            rel_parts = Path(p).parts
            if any(part in FORBIDDEN_PARTS for part in rel_parts):
                return False, f"refusing to patch forbidden path: {p}"
            if Path(p).name in LOCKFILE_NAMES:
                return False, f"refusing to patch lockfile: {p}"
            if any(fnmatch.fnmatch(Path(p).name, g) for g in FORBIDDEN_GLOBS):
                return False, f"refusing to patch sensitive file: {p}"
            stem = Path(p).stem.upper()
            if stem in WIN_RESERVED:
                return False, f"refusing reserved filename: {p}"
            if permitted_paths is not None and p not in permitted_paths:
                return False, f"file not in retrieval set: {p}"
        return True, "ok"
```

The `permitted_paths` set comes from the RAG result paths
([§2](02-rag-search.md)) — the single biggest brake on
file-path hallucination.

## 4.4 Mtime / sha freshness check (anti-stale-edit)

The LLM read the file at time T; the user (or another agent) may have
edited it between T and the apply. Reject the patch if the file
moved underneath us.

```python
import hashlib

class FreshnessChecker:
    """Reject the patch if any read file moved underneath us."""

    def __init__(self, repo: Path):
        self.repo = Path(repo)

    @staticmethod
    def file_sha(path: Path) -> str:
        return hashlib.blake2b(path.read_bytes(), digest_size=20).hexdigest()

    def run(self, snapshot: dict[str, str]) -> tuple[bool, str]:
        """snapshot: {path: sha20} captured at the moment the LLM read each file."""
        for rel, sha in snapshot.items():
            p = self.repo / rel
            if not p.exists():
                return False, f"file vanished: {rel}"
            if self.file_sha(p) != sha:
                return False, f"file changed since read: {rel} (re-read and retry)"
        return True, "ok"

    def snapshot(self, paths: list[str]) -> dict[str, str]:
        """Helper: take a fresh sha snapshot of paths after a successful commit."""
        out: dict[str, str] = {}
        for rel in paths:
            p = self.repo / rel
            if p.exists():
                out[rel] = self.file_sha(p)
        return out
```

The agent loop ([README](README.md) §`agent_loop`) records the sha of
every file it reads; the patcher refuses to apply if any of those
sha's no longer match. The LLM is then told "file `X` changed; re-read
and retry" and the loop re-issues retrieval. Cursor and Aider both
implement this gate; without it, two-window edits silently destroy
work.

## 4.5 Line-ending + encoding preservation (per file, not global)

A repo can mix CRLF (Windows-authored), LF (Unix), and even a single
file that's predominantly LF with three CRLF lines. **Detect per-file
and preserve.** Never let the editor or LLM normalize.

```python
import codecs, os, fnmatch
from dataclasses import dataclass


@dataclass
class FileStyle:
    line_ending: str        # "\n" or "\r\n"
    bom: bytes
    encoding: str
    final_newline: bool

    @staticmethod
    def detect_line_ending(raw: bytes) -> str:
        crlf = raw.count(b"\r\n")
        lf   = raw.count(b"\n") - crlf
        if crlf == 0 and lf == 0: return os.linesep
        return "\r\n" if crlf >= lf else "\n"

    @staticmethod
    def detect_bom(raw: bytes) -> tuple[bytes, str]:
        """Return (bom_bytes, encoding_name)."""
        for bom, enc in (
            (codecs.BOM_UTF8,    "utf-8-sig"),
            (codecs.BOM_UTF16_LE,"utf-16-le"),
            (codecs.BOM_UTF16_BE,"utf-16-be"),
        ):
            if raw.startswith(bom):
                return bom, enc
        return b"", "utf-8"

    @staticmethod
    def detect_final_newline(raw: bytes) -> bool:
        return raw.endswith(b"\n") or raw.endswith(b"\r\n")

    @classmethod
    def of(cls, path: Path) -> "FileStyle":
        raw = path.read_bytes()
        bom, enc = cls.detect_bom(raw)
        return cls(
            line_ending   = cls.detect_line_ending(raw),
            bom           = bom,
            encoding      = enc,
            final_newline = cls.detect_final_newline(raw),
        )

    @classmethod
    def default(cls) -> "FileStyle":
        return cls(line_ending="\n", bom=b"", encoding="utf-8", final_newline=True)

    def normalize(self, text: str) -> bytes:
        """Render `text` into bytes that preserve this file's style."""
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        if self.line_ending == "\r\n":
            text = text.replace("\n", "\r\n")
        if self.final_newline and not text.endswith(("\n", "\r\n")):
            text += self.line_ending
        body = text.encode(self.encoding.replace("-sig", ""), errors="strict")
        return self.bom + body


class FileStyleDetector:
    """Honors `.gitattributes` (text=auto, eol=lf|crlf, binary)
    over raw byte sniffing — the user's repo settings win."""

    def __init__(self, repo: Path | None = None):
        self.repo = repo
        self._attrs = self._load_attrs() if repo else {}

    def _load_attrs(self) -> dict:
        f = self.repo / ".gitattributes"
        if not f.exists(): return {}
        out = {}
        for line in f.read_text("utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#"): continue
            pat, *attrs = line.split()
            out[pat] = dict(a.split("=", 1) if "=" in a else (a, "true")
                            for a in attrs)
        return out

    def _attr_for(self, rel: str) -> dict:
        for pat, attrs in self._attrs.items():
            if fnmatch.fnmatch(rel, pat): return attrs
        return {}

    def of(self, path: Path) -> FileStyle:
        style = FileStyle.of(path) if path.exists() else FileStyle.default()
        if not self.repo: return style
        try:
            rel = str(path.relative_to(self.repo))
        except ValueError:
            return style
        attrs = self._attr_for(rel)
        eol = attrs.get("eol")
        if   eol == "lf":   style.line_ending = "\n"
        elif eol == "crlf": style.line_ending = "\r\n"
        return style
```

When writing back, call `style.normalize(text)` to materialize the
bytes — no free helpers needed.

## 4.6 Atomic, transactional writes

```python
import os, tempfile
from pathlib import Path


class AtomicWriter:
    """tmp + os.replace + chmod restore. The styler is injected so the
    instance method `.write()` can preserve per-file CRLF/BOM/encoding."""

    def __init__(self, styler: FileStyleDetector):
        self.styler = styler

    @staticmethod
    def write_bytes(path: Path, data: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-",
                                   suffix=path.suffix or ".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            # Best-effort fsync so a power loss doesn't leave a zero-byte file.
            try:
                with open(tmp, "rb") as f: os.fsync(f.fileno())
            except OSError: pass
            os.replace(tmp, path)              # atomic on POSIX & NTFS
        except Exception:
            try: os.unlink(tmp)
            except OSError: pass
            raise

    @staticmethod
    def write_text(path: Path, text: str,
                   style: FileStyle | None = None,
                   mode: int | None = None) -> None:
        """Preserves the file's POSIX mode bits if it already exists — critical
        for executable scripts (#!/usr/bin/env python with chmod +x)."""
        if mode is None and path.exists():
            mode = path.stat().st_mode & 0o777
        style = style or (FileStyle.of(path) if path.exists() else FileStyle.default())
        AtomicWriter.write_bytes(path, style.normalize(text))
        if mode is not None:
            try: os.chmod(path, mode)
            except OSError: pass

    def write(self, path: Path, text: str, *, mode: int | None = None) -> None:
        """Instance form: routes through the injected styler so
        `.gitattributes` is honored."""
        AtomicWriter.write_text(path, text,
                                style=self.styler.of(path),
                                mode=mode)
```

`os.replace` is atomic on every modern OS; the editor / file watcher
sees one event, never a half-written file. **`os.replace` does NOT
preserve the destination's mode bits** — we re-`chmod` afterwards so
`scripts/release.sh` stays executable across edits.

## 4.7 Stash-based rollback (transactional multi-file edits)

The single most important production technique: **before any edit,
take a `git stash` of the untracked-too working tree**, apply, gate,
and roll back to the stash on any failure. Atomic across N files for
free.

```python
import subprocess, uuid


class EditTransaction:
    """Context manager: on __exit__ with an exception, restore the stash."""

    def __init__(self, repo: str, *, label: str = ""):
        self.repo  = repo
        self.label = label or f"agent-tx-{uuid.uuid4().hex[:8]}"
        self.stash_ref: str | None = None
        self.committed = False

    @staticmethod
    def _run(cmd: list[str], cwd: str) -> subprocess.CompletedProcess:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)

    def __enter__(self):
        # --include-untracked: also stash newly-created files
        # --keep-index:        leave a clean index for callers that stage manually
        r = self._run(["git", "stash", "push", "--include-untracked",
                       "--keep-index", "-m", self.label], cwd=self.repo)
        if "No local changes to save" not in r.stdout:
            self.stash_ref = self.label    # name lookup is cheaper than parsing reflog
        return self

    def commit(self):
        """Discard the stash — edits are accepted."""
        if self.stash_ref:
            self._run(["git", "stash", "drop", f"stash@{{0}}"], cwd=self.repo)
            self.stash_ref = None
        self.committed = True

    def rollback(self):
        """Restore working tree to the stash snapshot."""
        # First, throw away any current uncommitted changes the patch made.
        self._run(["git", "checkout", "--", "."], cwd=self.repo)
        self._run(["git", "clean", "-fd"], cwd=self.repo)        # newly-created files
        if self.stash_ref:
            self._run(["git", "stash", "pop", f"stash@{{0}}"], cwd=self.repo)
            self.stash_ref = None

    def __exit__(self, exc_type, *_):
        if self.committed:
            return False
        try:
            self.rollback()
        except Exception:
            # Last-ditch: at minimum reset the index so a follow-up
            # `git status` shows something useful. Never raise from __exit__.
            try: self._run(["git", "reset", "--hard"], cwd=self.repo)
            except Exception: pass
        return False                       # never swallow exceptions
```

Usage pattern:

```python
with EditTransaction(repo) as tx:
    sr.run(edit_text)               # SearchReplaceApplier
    if not gates.pre_flight(touched)[0]:
        raise EditRejected("typecheck failed")
    tx.commit()
```

If the function returns normally and `commit()` was called, the
edits stay. Anything else — exception, gate failure, Ctrl-C — and
the working tree is byte-identical to the pre-edit state.

## 4.8 Apply paths

### 4.8.1 SEARCH/REPLACE applier

All directive parsing + apply strategies live on `SearchReplaceApplier`.
Strict / fuzzy / idempotent are class-level strategies; the instance
`.run()` parses the edit pack and dispatches based on cfg flags.

```python
import re


class SearchReplaceApplier:
    SR_BLOCK = re.compile(
        r"\*\*\* Edit: (?P<path>.+?)\n"
        r"<<<<<<< SEARCH\n(?P<search>.*?)\n=======\n(?P<replace>.*?)\n>>>>>>> REPLACE",
        re.S,
    )
    NEW_BLOCK = re.compile(
        r"\*\*\* New: (?P<path>.+?)\n>>>>>>> REPLACE\n(?P<body>.*?)(?=\n\*\*\* |\Z)",
        re.S,
    )
    DELETE_DIRECTIVE = re.compile(r"\*\*\* Delete: (?P<path>.+)$", re.M)
    RENAME_DIRECTIVE = re.compile(r"\*\*\* Rename: (?P<old>.+?) -> (?P<new>.+)$", re.M)

    def __init__(self, cfg: "PatchConfig", repo: Path,
                 writer: AtomicWriter | None = None):
        self.cfg, self.repo = cfg, Path(repo)
        self.writer = writer or AtomicWriter(FileStyleDetector(self.repo))

    @classmethod
    def has_directives(cls, text: str) -> bool:
        return (cls.SR_BLOCK.search(text) is not None
                or cls.NEW_BLOCK.search(text) is not None
                or cls.DELETE_DIRECTIVE.search(text) is not None
                or cls.RENAME_DIRECTIVE.search(text) is not None)

    @staticmethod
    def apply_strict(repo: Path, rel: str, search: str, replace: str,
                     writer: AtomicWriter) -> dict:
        p = repo / rel
        if not p.exists():
            return {"ok": False, "path": rel, "reason": "file-missing"}
        style = FileStyle.of(p)
        src   = p.read_bytes().decode(style.encoding, errors="strict")
        # Normalize the SEARCH block's line endings to the file's actual style.
        needle = search.replace("\r\n", "\n")
        hay    = src.replace("\r\n", "\n")
        count  = hay.count(needle)
        if count == 0:
            return {"ok": False, "path": rel, "reason": "search-not-found"}
        if count > 1:
            return {"ok": False, "path": rel,
                    "reason": f"search-ambiguous-{count}-matches"}
        new_body = hay.replace(needle, replace.replace("\r\n", "\n"), 1)
        writer.write(p, new_body)
        return {"ok": True, "path": rel, "reason": "applied"}

    def _select_apply(self):
        """Pick the strongest variant the cfg allows."""
        if self.cfg.idempotent:
            return self.apply_idempotent
        if self.cfg.fuzzy_search:
            return self.apply_fuzzy
        return lambda repo, rel, s, r, writer: self.apply_strict(repo, rel, s, r, writer)

    def run(self, edit_text: str) -> list[dict]:
        out: list[dict] = []
        apply = self._select_apply()
        for m in self.SR_BLOCK.finditer(edit_text):
            out.append(apply(self.repo, m.group("path").strip(),
                             m.group("search"), m.group("replace"), self.writer))
        for m in self.NEW_BLOCK.finditer(edit_text):
            rel = m.group("path").strip()
            p = self.repo / rel
            if p.exists():
                out.append({"ok": False, "path": rel, "reason": "exists"})
                continue
            self.writer.write(p, m.group("body"))
            out.append({"ok": True, "path": rel, "reason": "created"})
        for m in self.DELETE_DIRECTIVE.finditer(edit_text):
            rel = m.group("path").strip()
            EditTransaction._run(["git", "rm", "-f", "--", rel], cwd=str(self.repo))
            out.append({"ok": True, "path": rel, "reason": "deleted"})
        for m in self.RENAME_DIRECTIVE.finditer(edit_text):
            old, new = m.group("old").strip(), m.group("new").strip()
            EditTransaction._run(["git", "mv", "--", old, new], cwd=str(self.repo))
            out.append({"ok": True, "path": new, "reason": f"renamed-from-{old}"})
        return out
```

### 4.8.2 Unified-diff applier (with 3-way fallback)

```python
class UnifiedDiffApplier:
    def __init__(self, repo: Path):
        self.repo = Path(repo)

    @staticmethod
    def _run(cmd: list[str], cwd: str) -> subprocess.CompletedProcess:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)

    def run(self, patch_text: str) -> dict:
        repo = str(self.repo)
        # Sweep stale .rej files from a previous failed attempt so we don't
        # confuse them with new ones.
        for stale in self.repo.rglob("*.rej"):
            try: stale.unlink()
            except OSError: pass

        with tempfile.NamedTemporaryFile("w", suffix=".patch", delete=False,
                                         encoding="utf-8") as f:
            f.write(patch_text)
            patch_file = f.name
        try:
            # 1) strict dry-run
            chk = self._run(["git", "apply", "--check", patch_file], cwd=repo)
            if chk.returncode == 0:
                ap = self._run(["git", "apply", "--recount", "--whitespace=nowarn",
                                patch_file], cwd=repo)
                if ap.returncode == 0:
                    return {"ok": True, "mode": "strict"}

            # 2) 3-way merge — uses the index's blob to recover from drift
            ap3 = self._run(["git", "apply", "--3way", "--recount", patch_file],
                            cwd=repo)
            if ap3.returncode == 0:
                return {"ok": True, "mode": "3way"}

            # 3) per-hunk salvage with --reject
            apr = self._run(["git", "apply", "--reject", "--recount", patch_file],
                            cwd=repo)
            rejs = sorted(str(p.relative_to(self.repo))
                          for p in self.repo.rglob("*.rej"))
            return {
                "ok":      apr.returncode == 0 and not rejs,
                "mode":    "reject",
                "rejects": rejs,
                "stderr":  apr.stderr.strip(),
            }
        finally:
            try: os.unlink(patch_file)
            except OSError: pass
```

> Useful flags: `--check` (dry-run), `--3way` (drift recovery via the
> index's stored blob), `--reject` (per-hunk salvage), `--recount`
> (tolerate off-by-one in `@@`), `--whitespace=nowarn` (don't fight
> over trailing-space pedantry). Avoid `--whitespace=fix` — it
> silently rewrites *unrelated* trailing whitespace and balloons the
> diff.

### 4.8.3 AST-anchored applier

Uses [§3.9 SymbolIndex](03-ast-parsing.md) — no line numbers needed.

```python
import textwrap


class AstApplier:
    """Symbol-anchored body splice. The symbol index is injected so
    this class has no module-level dependency on §3."""

    def __init__(self, repo: Path, symbol_index=None):
        self.repo = Path(repo)
        self.idx  = symbol_index

    @staticmethod
    def _splice(lines: list[str], def_line: str, body: str,
                start: int, end: int) -> str:
        head     = "".join(lines[: start - 1])
        tail     = "".join(lines[end:])
        body     = textwrap.dedent(body).rstrip("\n")
        base     = len(def_line) - len(def_line.lstrip())
        indented = textwrap.indent(body, " " * (base + 4)) + "\n"
        return head + def_line + indented + tail

    def replace_body(self, fqn: str, new_body: str) -> dict:
        if self.idx is None:
            return {"ok": False, "reason": "no-symbol-index"}
        sym = self.idx.by_fqn.get(fqn)
        if sym is None:
            return {"ok": False, "reason": f"symbol-not-found: {fqn}"}
        p = self.repo / sym.file
        style = FileStyle.of(p)
        lines = p.read_text(encoding=style.encoding).splitlines(keepends=True)
        # Symbol.start_line/.end_line are 1-based, inclusive (see §3.4).
        def_line = lines[sym.start_line - 1]
        new_text = self._splice(lines, def_line, new_body,
                                sym.start_line, sym.end_line)
        AtomicWriter.write_text(p, new_text, style=style)
        return {"ok": True, "fqn": fqn, "lines": (sym.start_line, sym.end_line)}
```

For `rename_symbol` always defer to LSP ([§19](19-lsp.md)) — string
replace breaks on shadowing, dotted attribute access, and string
literals.

## 4.9 Pre-flight gates (cheap → expensive, fail fast)

Run **inside** the `EditTransaction` so any failure rolls back. Each
gate is a `GateRunner` `@staticmethod` returning `(ok, message)`. The
first failure aborts. The instance binds repo + sandbox + test_cmd.

```python
from typing import Callable, Iterable
Gate = Callable[[Path, list[str]], tuple[bool, str]]


class GateRunner:
    """syntax → lint → type → tests pipeline (§4.9)."""

    def __init__(self, repo: Path,
                 gates: Iterable[Gate] | None = None,
                 test_cmd: list[str] | None = None,
                 sandbox=None, timeout_s: int = 180):
        self.repo     = Path(repo)
        self.gates    = tuple(gates) if gates is not None else self.default_gates()
        self.test_cmd = test_cmd
        self.sandbox  = sandbox
        self.timeout  = timeout_s

    @staticmethod
    def _run(cmd: list[str], cwd: str) -> subprocess.CompletedProcess:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)

    @staticmethod
    def gate_syntax(repo: Path, touched: list[str]) -> tuple[bool, str]:
        """Reject if any touched file has new parser errors. Cheapest gate."""
        for rel in touched:
            p = repo / rel
            if not p.exists(): continue
            if rel.endswith(".py"):
                try:
                    compile(p.read_text(encoding="utf-8", errors="replace"),
                            str(p), "exec")
                except SyntaxError as e:
                    return False, f"python SyntaxError in {rel}: {e}"
            # tree-sitter delta check via §3 SymbolIndex happens upstream.
        return True, "ok"

    @staticmethod
    def _ruff_violations(repo: Path, py_files: list[str]
                         ) -> tuple[bool, str]:
        r = GateRunner._run(["ruff", "check", "--quiet", *py_files], cwd=str(repo))
        if r.returncode not in (0, 1): return True, "ruff-unavailable"   # tool missing
        if r.returncode == 1: return False, f"ruff: {r.stdout.strip()[:1000]}"
        return True, "ok"

    @classmethod
    def gate_lint(cls, repo: Path, touched: list[str]) -> tuple[bool, str]:
        py = [t for t in touched if t.endswith(".py")]
        if py: return cls._ruff_violations(repo, py)
        # add eslint, golangci-lint, etc. dispatched on file extension
        return True, "ok"

    @staticmethod
    def gate_typecheck(repo: Path, touched: list[str]) -> tuple[bool, str]:
        py = [t for t in touched if t.endswith(".py")]
        if py:
            r = GateRunner._run(["mypy", "--no-color-output",
                                 "--no-error-summary", *py], cwd=str(repo))
            if r.returncode == 0: return True, "ok"
            if "command not found" in r.stderr.lower(): return True, "mypy-unavailable"
            return False, f"mypy: {r.stdout.strip()[:1500]}"
        return True, "ok"

    @classmethod
    def default_gates(cls) -> tuple[Gate, ...]:
        return (cls.gate_syntax, cls.gate_lint, cls.gate_typecheck)

    def _run_tests(self, touched: list[str]) -> tuple[bool, str]:
        """Run inside §11 sandbox. Test selection is the caller's job — for
        speed, restrict to tests near `touched`."""
        if not self.test_cmd: return True, "no-tests"
        try:
            if self.sandbox:
                r = self.sandbox.run(self.test_cmd, timeout=self.timeout)
            else:
                r = subprocess.run(self.test_cmd, cwd=str(self.repo),
                                   capture_output=True, text=True,
                                   timeout=self.timeout)
        except subprocess.TimeoutExpired:
            return False, f"timeout after {self.timeout}s"
        if r.returncode == 0: return True, "ok"
        out = (r.stdout or "")[-2000:] + (r.stderr or "")[-2000:]
        return False, out

    def pre_flight(self, touched: list[str]) -> tuple[bool, str]:
        for g in self.gates:
            ok, msg = g(self.repo, touched)
            if not ok:
                return False, f"{g.__name__}: {msg}"
        return True, "ok"

    def tests(self, touched: list[str]) -> tuple[bool, str]:
        return self._run_tests(touched)
```

The order — **syntax → lint → type → tests** — is deliberate. Each
catches the cheapest, tightest class of bug first. A syntax error
detected in 5 ms saves you a 60 s test run.

## 4.10 Structured failure categorization

Hand the LLM a **machine-tagged** failure, not a 4 KB blob. It loops
faster.

```python
class FailureKind:
    SEARCH_NOT_FOUND   = "search_not_found"      # → LLM: re-read file
    SEARCH_AMBIGUOUS   = "search_ambiguous"      # → LLM: expand context
    PATCH_DRIFT        = "patch_drift"           # → LLM: re-read file
    PATH_HALLUCINATED  = "path_hallucinated"     # → LLM: pick a real path
    PATH_ESCAPE        = "path_escape"           # → hard fail, never retry
    PATH_FORBIDDEN     = "path_forbidden"        # → hard fail (.git, secrets)
    LOCKFILE_PROTECTED = "lockfile_protected"    # → hard fail
    CONFLICT_MARKERS_PRESENT = "conflict_markers_present"  # → hard fail
    FILE_CHANGED       = "file_changed"          # → LLM: re-read and retry
    FILE_MISSING       = "file_missing"          # → LLM: typo? use create_file?
    FILE_EXISTS        = "file_exists"           # → LLM: use Edit not New
    SYNTAX_ERROR       = "syntax_error"          # → LLM: include parser msg
    LINT_ERROR         = "lint_error"            # → LLM: include lint msg
    TYPE_ERROR         = "type_error"            # → LLM: include mypy/tsc msg
    TEST_FAILURE       = "test_failure"          # → LLM: include failing test
    GATE_TIMEOUT       = "gate_timeout"          # → LLM: shrink edit
    PERMISSION_DENIED  = "permission_denied"     # → hard fail (§14)
    UNKNOWN            = "unknown"

HARD_FAILS = {FailureKind.PATH_ESCAPE, FailureKind.PATH_FORBIDDEN,
              FailureKind.LOCKFILE_PROTECTED,
              FailureKind.CONFLICT_MARKERS_PRESENT,
              FailureKind.PERMISSION_DENIED}


class FailureClassifier:
    """msg → `FailureKind`. Classmethod `.classify` is the canonical
    entry point; instance `.kind_of` / `.is_hard` exist for the
    `PatchApplier` orchestrator and are thin wrappers."""

    # Direct, deterministic mapping from applier reason strings → FailureKind.
    # Avoid fuzzy substring matching that silently mislabels failures.
    _REASON_MAP = {
        "file-missing":          FailureKind.FILE_MISSING,
        "exists":                FailureKind.FILE_EXISTS,
        "search-not-found":      FailureKind.SEARCH_NOT_FOUND,
    }

    @classmethod
    def classify(cls, msg: str) -> str:
        m = (msg or "").lower()
        for k, v in cls._REASON_MAP.items():
            if k in m: return v
        if "search-ambiguous"   in m: return FailureKind.SEARCH_AMBIGUOUS
        if "path escapes"       in m: return FailureKind.PATH_ESCAPE
        if "forbidden"          in m: return FailureKind.PATH_FORBIDDEN
        if "lockfile"           in m: return FailureKind.LOCKFILE_PROTECTED
        if "changed since read" in m or "vanished" in m: return FailureKind.FILE_CHANGED
        if "syntaxerror"        in m: return FailureKind.SYNTAX_ERROR
        if "ruff"               in m: return FailureKind.LINT_ERROR
        if "mypy" in m or "tsc" in m: return FailureKind.TYPE_ERROR
        if "timeout"            in m: return FailureKind.GATE_TIMEOUT
        if "permission"         in m: return FailureKind.PERMISSION_DENIED
        return FailureKind.UNKNOWN

    def kind_of(self, msg: str) -> str:
        return self.classify(msg)

    def is_hard(self, kind: str) -> bool:
        return kind in HARD_FAILS
```

## 4.11 The end-to-end `PatchApplier.apply_edit`

Single entry point for the agent loop ([README](README.md)). Returns
an `EditResult` the loop can feed back into the next LLM turn. The
canonical class definition lives in [Step 8](#step-8--patchapplier-orchestrator).

```python
patcher = PatchApplier(cfg, repo, store=store, symbol_index=sym_idx,
                       test_cmd=["pytest", "-q"])

result = patcher.apply_edit(
    edit_text,
    read_snapshot   = {"src/a.py": sha},   # {path: sha20} from when LLM read
    permitted_paths = {"src/a.py"},        # RAG-gated paths
    label           = "fix top_k default",
    dry_run         = False,
)
```

The orchestrator method `apply_edit(...)` walks: validator → freshness
→ conflict scan → `EditTransaction` → search-replace + unified-diff
appliers → pre-flight gates → tests → optional `dry_run` rollback →
`commit` → reindex + audit + blast.

## 4.12 The agent retry loop (`PatchApplier.apply_with_retry`)

The retry loop is a method on `PatchApplier`, not a free function. It
wraps `apply_edit` and feeds the structured `EditResult.kind` back to
the LLM. Canonical definition: [Step 8](#step-8--patchapplier-orchestrator).

```python
result = patcher.apply_with_retry(
    task            = "add a top_k arg",
    propose         = llm_propose,            # callable: (task, last_failure, attempt) → str
    read_snapshot   = {"src/a.py": sha},
    permitted_paths = {"src/a.py"},
)
```

`propose` receives `last_failure` so the next prompt includes the
structured error. `HARD_FAILS` short-circuit the loop;
`FILE_CHANGED` clears the `read_snapshot` so the next attempt
re-reads.

## 4.13 Edit transcript / audit log

Every applied edit gets one append-only line. Cheap to produce,
priceless when debugging "why did the agent change *that*?" three
days later.

```python
import json, time


class AuditLog:
    """Append-only edits.jsonl. One line per applied edit."""

    def __init__(self, path: str | Path = ".agent/edits.jsonl"):
        self.path = Path(path)

    @staticmethod
    def _git_head(repo: Path) -> str:
        return EditTransaction._run(["git", "rev-parse", "HEAD"],
                                    cwd=str(repo)).stdout.strip()

    def append(self, repo: Path, edit_text: str, touched: list[str],
               *, label: str = "") -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        rec = {
            "ts":        time.time(),
            "label":     label,
            "head":      self._git_head(repo),
            "touched":   touched,
            "patch_sha": hashlib.blake2b(edit_text.encode(), digest_size=10).hexdigest(),
            "patch":     edit_text,
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
```

## 4.14 Coordination with format-on-save / pre-commit hooks

A user has `format-on-save` (Prettier, Black, gofmt) wired into their
editor. The agent writes a file — the editor's watcher fires the
formatter — the file moves underneath the agent's next freshness
check → spurious `FILE_CHANGED`.

Two defenses:

1. **Run the project's formatter as a final post-apply step yourself**,
   inside the transaction, *before* the gates. Then the file the
   editor sees is already formatted; the watcher is a no-op.
2. **Re-take the read_snapshot** for `touched` files immediately after
   `tx.commit()`, so the next LLM turn sees the post-formatter sha.

```python
class Formatter:
    """Format-on-save coop + hook detection. Runs the project's
    formatter inside the transaction so the editor's watcher is a no-op."""

    FORMATTERS_BY_EXT = {
        ".py":  ["ruff", "format"],
        ".js":  ["prettier", "--write"],
        ".ts":  ["prettier", "--write"],
        ".go":  ["gofmt", "-w"],
        ".rs":  ["rustfmt"],
    }

    def __init__(self, repo: Path, enabled: bool = True):
        self.repo, self.enabled = Path(repo), enabled

    def run(self, touched: list[str]) -> None:
        if not self.enabled: return
        by_ext: dict[str, list[str]] = {}
        for t in touched:
            ext = Path(t).suffix
            if ext in self.FORMATTERS_BY_EXT:
                by_ext.setdefault(ext, []).append(t)
        for ext, files in by_ext.items():
            EditTransaction._run([*self.FORMATTERS_BY_EXT[ext], *files],
                                 cwd=str(self.repo))

    @staticmethod
    def detect_hooks(repo: Path) -> list[str]:
        out = []
        if (repo / ".husky").is_dir():                          out.append("husky")
        if (repo / ".pre-commit-config.yaml").exists():         out.append("pre-commit")
        if (repo / "lefthook.yml").exists():                    out.append("lefthook")
        if (repo / ".git" / "hooks" / "pre-commit").exists():   out.append("git-pre-commit")
        return out
```

## 4.15 Fuzzy SEARCH retry (whitespace-tolerant)

The LLM produces a SEARCH block whose lines are right but the
leading indentation got squished from 4 spaces to 2, or trailing
whitespace got trimmed. Strict equality fails. Before bouncing the
edit back to the model, retry with a tightly-scoped fuzzy match —
but **only** for whitespace differences, never for content. Anything
broader is too dangerous.

```python
import re


# Extra strategies on SearchReplaceApplier — fuzzy and idempotent are
# classmethods so they can be unit-tested without instantiating the
# applier.
class SearchReplaceApplier(SearchReplaceApplier):  # type: ignore[no-redef]   # (shown here for §4.15-§4.16; in code it's one class)
    _WS = re.compile(r"[ \t]+")

    @classmethod
    def _ws_normal(cls, s: str) -> str:
        """Collapse runs of spaces/tabs and strip trailing WS per line.
        Preserves line *count* and non-WS content exactly — safe to compare on."""
        return "\n".join(cls._WS.sub(" ", line).rstrip() for line in s.splitlines())

    @classmethod
    def apply_fuzzy(cls, repo: Path, rel: str, search: str, replace: str,
                    writer: AtomicWriter) -> dict:
        strict = cls.apply_strict(repo, rel, search, replace, writer)
        if strict["ok"] or strict["reason"] != "search-not-found":
            return strict

        p = repo / rel
        style = FileStyle.of(p)
        src   = p.read_bytes().decode(style.encoding, errors="strict")
        needle_n = cls._ws_normal(search.replace("\r\n", "\n"))
        src_lines = src.replace("\r\n", "\n").splitlines()
        needle_lines = search.replace("\r\n", "\n").splitlines()
        n = len(needle_lines)

        matches = []
        for i in range(0, len(src_lines) - n + 1):
            window = "\n".join(src_lines[i:i + n])
            if cls._ws_normal(window) == needle_n:
                matches.append((i, window))
        if len(matches) == 0:
            return {"ok": False, "path": rel, "reason": "search-not-found"}
        if len(matches) > 1:
            return {"ok": False, "path": rel,
                    "reason": f"search-ambiguous-{len(matches)}-matches"}

        i, _ = matches[0]
        new_body = "\n".join(src_lines[:i] + [replace] + src_lines[i + n:])
        writer.write(p, new_body)
        return {"ok": True, "path": rel, "reason": "applied-fuzzy-ws"}
```

Gate fuzzy mode behind `cfg.fuzzy_search` so audited / regulated
deployments can disable it. The `applied-fuzzy-ws` reason flows to the
audit log so reviewers can see which edits used the relaxed path.

## 4.16 Idempotency + dry-run preview

Idempotency is the single most-overlooked safety: the same SEARCH
block applied twice should be a no-op (because the SEARCH text no
longer exists after the first application). The applier already
returns `search-not-found` in that case — reclassify it as a soft
success when the REPLACE text *is* present, so a duplicate edit is a
no-op rather than an error.

```python
class SearchReplaceApplier(SearchReplaceApplier):  # type: ignore[no-redef]
    @classmethod
    def apply_idempotent(cls, repo: Path, rel: str, search: str, replace: str,
                         writer: AtomicWriter) -> dict:
        r = cls.apply_fuzzy(repo, rel, search, replace, writer)
        if r["ok"] or r["reason"] != "search-not-found":
            return r
        body = (repo / rel).read_text(encoding="utf-8", errors="replace")
        if replace.strip() and replace in body:
            return {"ok": True, "path": rel, "reason": "already-applied"}
        return r
```

For `dry_run=True` `PatchApplier.apply_edit(...)` runs every stage
end-to-end — including gates — inside the transaction and **rolls
back even on success**, returning the diff. This is what the [§13
diff review](13-diff-review.md) UI calls when the human is in the loop.

## 4.17 Hook policy — cooperate, don't bypass

Never pass `--no-verify` to git. Pre-commit hooks are part of the
project's contract; bypassing them corrupts the repo's quality
gradient and trains users to distrust the agent. Three rules:

1. **At commit time**, run hooks normally. If they fail, surface the
   output as a `LINT_ERROR` / `TYPE_ERROR` and let the retry loop fix
   it.
2. **Don't fight format-on-save**. Run the project's formatter
   yourself (`Formatter(repo).run(touched)` from §4.14) inside the
   transaction so the editor's reformatter is a no-op.
3. **Detect husky / pre-commit / lefthook** and report which hook
   failed in the structured error so the LLM has surgical context
   ("prettier rejected your edit"), not a 4 KB stderr blob.

```python
# Hook detection lives on Formatter (§4.14) — no free helper.
hooks = Formatter.detect_hooks(repo)         # ["husky", "pre-commit", ...]
```

## 4.18 Blast-radius reporting

Every successful edit returns a small, structured impact summary so
the agent loop / UI can decide whether to pause for human review
([§13](13-diff-review.md)). Cheap to compute, expensive to omit.

```python
class BlastRadius:
    """Counts vs HEAD (or vs a prior sha if you commit per-edit)."""

    def __init__(self, repo: Path):
        self.repo = Path(repo)

    @staticmethod
    def _run(cmd: list[str], cwd: str) -> subprocess.CompletedProcess:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)

    def of(self, before_head: str | None = None) -> dict:
        base = before_head or "HEAD"
        repo = str(self.repo)
        out  = self._run(["git", "--no-pager", "diff", "--shortstat", base], cwd=repo)
        files = added = removed = 0
        if out.stdout:
            # " 3 files changed, 17 insertions(+), 4 deletions(-)"
            for tok in out.stdout.split(","):
                if "file"      in tok: files   = int(tok.strip().split()[0])
                if "insertion" in tok: added   = int(tok.strip().split()[0])
                if "deletion"  in tok: removed = int(tok.strip().split()[0])
        name_only = self._run(["git", "--no-pager", "diff", "--name-only", base],
                              cwd=repo).stdout.split()
        return {"files_changed": files, "lines_added": added,
                "lines_removed": removed, "paths": name_only}
```

Attach `BlastRadius(repo).of()` to the success record. Trigger
human-confirm in [§13](13-diff-review.md) when `files_changed > 5` or
`lines_added + lines_removed > 200` (configurable per
[§23](23-config.md)).

## 4.19 Multi-file refactor — the `--3way` advantage worked example

LLM proposes a unified diff against `src/users/repo.py`, but the user
has been live-editing the file (added a docstring at the top,
shifting every line down by 5). Strict apply fails. `--3way` succeeds
because the patch was generated against an *index-known blob* and
git can re-anchor by content. This is why the unified-diff applier
in [§4.8.2](#482-unified-diff-applier-with-3-way-fallback) tries
strict first, then `--3way`, then per-hunk `--reject` — three free
quality lifts for the LLM.

## 4.20 What the LLM tools look like ([§9](09-tool-calling.md))

```python
TOOLS = [
    {
      "name": "edit_search_replace",
      "description": "Apply one or more SEARCH/REPLACE blocks. Preferred.",
      "parameters": {"type": "object", "properties": {
          "edit_text": {"type": "string", "description": "Edit pack (§4.2.1)."},
      }, "required": ["edit_text"]},
    },
    {
      "name": "edit_unified_diff",
      "description": "Apply a unified diff. Use for cross-file refactors only.",
      "parameters": {"type": "object", "properties": {
          "patch": {"type": "string"},
      }, "required": ["patch"]},
    },
    {
      "name": "edit_symbol",
      "description": "Replace the body of a symbol identified by FQN (§3).",
      "parameters": {"type": "object", "properties": {
          "fqn":      {"type": "string"},
          "new_body": {"type": "string"},
      }, "required": ["fqn", "new_body"]},
    },
    {
      "name": "rename_symbol",
      "description": "Project-wide rename via LSP (§19). Updates all references.",
      "parameters": {"type": "object", "properties": {
          "fqn":      {"type": "string"},
          "new_name": {"type": "string"},
      }, "required": ["fqn", "new_name"]},
    },
    {
      "name": "create_file",
      "description": "Create a new file. Refuses if the path already exists.",
      "parameters": {"type": "object", "properties": {
          "path":    {"type": "string"},
          "content": {"type": "string"},
      }, "required": ["path", "content"]},
    },
    {
      "name": "delete_file",
      "description": "Delete a tracked file via `git rm`.",
      "parameters": {"type": "object", "properties": {
          "path": {"type": "string"},
      }, "required": ["path"]},
    },
]
```

## Pitfalls

```text
- LLM invents file paths                             → permitted_paths gated to RAG hits
- LLM patches `.git/`, `.env`, CI workflow          → FORBIDDEN_PARTS + FORBIDDEN_GLOBS
- Path basename = `CON` / `AUX` (Windows-fatal)      → WIN_RESERVED rejected statically
- Same edit applied twice raises an error            → idempotent variant returns no-op
- `--no-verify` to bypass hooks                      → NEVER; cooperate via §4.17
- chmod +x lost on every edit                        → AtomicWriter.write_text restores st_mode
- SEARCH block off by indentation only               → fuzzy WS retry §4.15 (gated)
- `_classify` substring-matches the wrong kind       → explicit _REASON_MAP table
- gate_tests ignores timeout                         → subprocess.run(timeout=…) honored
- Stale `.rej` files from prior attempt confuse next → sweep before retry §4.8.2
- Patch tempfile leaks under /tmp                    → try/finally os.unlink in §4.8.2
- Rollback itself raises during exit                 → last-ditch git reset --hard in __exit__
- Dry-run leaves changes on disk                     → dry_run=True returns diff THEN rolls back
- Audit log missing reindex linkage                  → store kwarg threaded into apply_edit
- Re-indent of new symbol body breaks blank lines    → textwrap.dedent + textwrap.indent
- Line numbers drift between read and apply          → SEARCH/REPLACE > unified diff;
                                                       unified diff falls back to --3way
- Multi-file edit half-applies, then errors          → EditTransaction with git stash rollback
- File changed under us between read and write       → FreshnessChecker.run on (path → sha)
- CRLF / LF normalization corrupts unrelated lines   → detect per file, preserve verbatim
- BOM stripped silently                              → detect_bom + restore on write
- Final-newline policy flipped                       → record + restore (file_style)
- Trailing whitespace "fixed" by --whitespace=fix    → use --whitespace=nowarn
- Patch applies but introduces SyntaxError           → gate_syntax (ast.parse + tree-sitter)
- Patch applies but breaks types / tests             → gate_typecheck + gate_tests INSIDE tx
- Tests run on host, can rm -rf /                    → gate_tests inside §11 sandbox
- Agent retries forever on path-escape attack        → HARD_FAILS set, no retry
- Lockfiles patched (package-lock.json, etc.)        → LOCKFILE_NAMES rejected statically
- 1 MB LLM "patch" wedges git apply                  → MAX_PATCH_BYTES + MAX_FILES_PER_PATCH
- SEARCH block ambiguous (matches 5 places)          → reject + tell LLM "expand context"
- SEARCH block from a stale read of the file         → FreshnessChecker.run + structured retry
- Symbol rename via string replace                   → use LSP rename_symbol; never sed/grep
- Symbolic-link path escape (/etc/passwd via link)   → resolve() + relative_to() containment
- Patch wins, then format-on-save trips next attempt → run formatter inside the tx
- "Apply succeeded" but new .rej files litter repo   → unified-diff applier returns rejects[]
- Index goes stale after edit                        → call reindex_changed (§1.9) post-commit
- `git stash pop` conflicts on rollback              → checkout -- . + clean -fd before pop
- LLM repeats the same broken patch each retry       → feed structured FailureKind back, not blob
- Missing trailing newline on patch                  → reject in PatchValidator.run
- Binary file in patch                               → reject; offer AtomicWriter.write_bytes path
- Empty SEARCH block (delete-everything bug)         → reject if search.strip() == ""
- New-file edit target already exists                → "*** New" applier checks p.exists()
- File deleted on disk but LLM still patches it      → FreshnessChecker.run returns "file vanished"
- One global text encoding assumption                → file_style detects per file
- Audit log lost between runs                        → append-only .agent/edits.jsonl
- "Apply, then test" without rollback on test fail   → tests INSIDE EditTransaction
- Whole-file rewrite tool given to the LLM           → don't expose it; force search/replace
```

## Output shape

```python
# Success
{
    "ok": True,
    "attempts": 1,
    "touched": ["src/image_search.py"],
    "diff":    "diff --git a/src/image_search.py b/src/image_search.py\n--- a/src/...\n",
    "blast":   {"files_changed": 1, "lines_added": 4, "lines_removed": 1,
                "paths": ["src/image_search.py"]},
}

# Dry-run preview (rolled back on disk; diff is what WOULD have happened)
{
    "ok": True, "dry_run": True, "touched": ["src/image_search.py"],
    "diff": "diff --git a/src/image_search.py b/src/image_search.py\n...",
}

# Failure (structured — feeds straight back into the LLM prompt)
{
    "ok":       False,
    "attempts": 2,
    "kind":     "test_failure",                 # one of FailureKind
    "msg":      "FAILED tests/test_search.py::test_top_k_default - assert ...",
    "touched":  ["src/image_search.py"],        # what we DID write before rollback
    "results": [
        {"ok": True,  "path": "src/image_search.py", "reason": "applied"},
    ],
}
```

The `kind` field is the contract for the [agent loop](README.md):
on `FILE_CHANGED` it forces a re-read; on `SEARCH_AMBIGUOUS` it
nudges the LLM to widen the SEARCH block; on anything in
`HARD_FAILS` it stops the loop entirely.

## Coding steps (class-based reference implementation)

The patcher is **fifteen cooperating classes** behind one
`PatchApplier.apply_edit(edit_text)` entry point. Each stage from
§4.3–§4.18 lives on its own class; nothing in this module is exposed
as a free function (OOP rule #6). All canonical class definitions are
inline in §4.3–§4.18 — Steps 0–9 below show only how they're wired
together.

```text
PatchApplier  ──orchestrates──┐
   │
   ├── PatchValidator         │  static guards (§4.3)
   ├── FreshnessChecker       │  sha-snapshot gate (§4.4)
   ├── FileStyle / FileStyleDetector
   │                          │  CRLF/BOM/encoding (§4.5)
   ├── AtomicWriter           │  tmp + os.replace + chmod (§4.6)
   ├── EditTransaction        │  git stash rollback (§4.7)
   ├── ConflictMarkerScanner  │  refuse merge-marker files
   ├── SearchReplaceApplier   │  SR / fuzzy / idempotent (§4.8.1, §4.15, §4.16)
   ├── UnifiedDiffApplier     │  strict → 3way → reject (§4.8.2)
   ├── AstApplier             │  symbol-anchored edits (§4.8.3)
   ├── GateRunner             │  syntax → lint → type → test (§4.9)
   ├── FailureClassifier      │  msg → FailureKind (§4.10)
   ├── AuditLog               │  append-only edits.jsonl (§4.13)
   ├── Formatter              │  format-on-save coop + hook detect (§4.14, §4.17)
   └── BlastRadius            │  diff --shortstat report (§4.18)
```

### Step 0 — config + dataclasses

```python
from dataclasses import dataclass, field

@dataclass
class PatchConfig:
    max_patch_bytes:     int  = MAX_PATCH_BYTES
    max_files_per_patch: int  = MAX_FILES_PER_PATCH
    max_retries:         int  = 3
    test_timeout_s:      int  = 180
    fuzzy_search:        bool = True
    idempotent:          bool = True
    audit_path:          str  = ".agent/edits.jsonl"

@dataclass
class EditResult:
    ok:        bool
    kind:      str | None         = None
    msg:       str | None         = None
    touched:   list[str]          = field(default_factory=list)
    diff:      str | None         = None
    blast:     dict | None        = None
    attempts:  int                = 1
    dry_run:   bool               = False
    results:   list[dict]         = field(default_factory=list)
```

### Steps 1–7 — collaborator classes

Each collaborator is defined in full inline at the section indicated:

| Step | Class                       | Section |
|------|-----------------------------|---------|
| 1    | `PatchValidator`            | §4.3    |
| 2    | `FreshnessChecker`          | §4.4    |
| 3a   | `FileStyle` / `FileStyleDetector` | §4.5 |
| 3b   | `AtomicWriter`              | §4.6    |
| 4    | `EditTransaction`           | §4.7    |
| 4b   | `ConflictMarkerScanner`     | (below) |
| 5a   | `SearchReplaceApplier`      | §4.8.1 + §4.15 + §4.16 |
| 5b   | `UnifiedDiffApplier`        | §4.8.2  |
| 5c   | `AstApplier`                | §4.8.3  |
| 6    | `GateRunner`                | §4.9    |
| 7a   | `FailureClassifier`         | §4.10   |
| 7b   | `AuditLog`                  | §4.13   |
| 7c   | `Formatter`                 | §4.14 + §4.17 |
| 7d   | `BlastRadius`               | §4.18   |

#### Conflict-marker scan (referenced in the Stage-1 flow)

A file with leftover `<<<<<<< HEAD` markers from a half-resolved
merge will silently "apply" SR blocks against the wrong half. Refuse
to edit any file that contains a conflict marker until the human
resolves it.

```python
import re
CONFLICT_RE = re.compile(rb"^<{7} |^={7}$|^>{7} ", re.M)


class ConflictMarkerScanner:
    """Pre-flight gate — returns the list of files with merge conflicts."""

    def scan(self, repo: Path, paths: list[str]) -> list[str]:
        bad = []
        for rel in paths:
            p = repo / rel
            try:
                if CONFLICT_RE.search(p.read_bytes()):
                    bad.append(rel)
            except OSError:
                continue
        return bad
```

### Step 8 — `PatchApplier` orchestrator

```python
class PatchApplier:
    """Single entry point for the agent loop. Compose once, call
    .apply_edit() per LLM-proposed edit. .apply_with_retry() wraps the
    structured-error feedback loop. No free functions are exposed."""

    def __init__(self, cfg: PatchConfig, repo: str, *,
                 store=None, symbol_index=None,
                 test_cmd: list[str] | None = None, sandbox=None):
        self.cfg   = cfg
        self.repo  = Path(repo).resolve()
        self.store = store

        self.validator   = PatchValidator(cfg, self.repo)
        self.fresh       = FreshnessChecker(self.repo)
        self.styler      = FileStyleDetector(self.repo)
        self.writer      = AtomicWriter(self.styler)
        self.conflicts   = ConflictMarkerScanner()
        self.sr          = SearchReplaceApplier(cfg, self.repo, writer=self.writer)
        self.ud          = UnifiedDiffApplier(self.repo)
        self.ast         = AstApplier(self.repo, symbol_index=symbol_index)
        self.gates       = GateRunner(self.repo, test_cmd=test_cmd,
                                      sandbox=sandbox, timeout_s=cfg.test_timeout_s)
        self.classifier  = FailureClassifier()
        self.audit       = AuditLog(cfg.audit_path)
        self.formatter   = Formatter(self.repo)
        self.blast       = BlastRadius(self.repo)

    # ---- single-shot ----
    def apply_edit(self, edit_text: str, *,
                   read_snapshot: dict[str, str] | None = None,
                   permitted_paths: set[str] | None = None,
                   dry_run: bool = False, label: str = "") -> EditResult:
        snap = read_snapshot or {}

        ok, why = self.validator.run(edit_text, permitted_paths)
        if not ok: return EditResult(ok=False, kind=self.classifier.kind_of(why), msg=why)

        ok, why = self.fresh.run(snap)
        if not ok: return EditResult(ok=False, kind=FailureKind.FILE_CHANGED, msg=why)

        touched_paths = PatchValidator.parse_touched_paths(edit_text)
        bad = self.conflicts.scan(self.repo, touched_paths)
        if bad:
            return EditResult(ok=False,
                              kind=FailureKind.CONFLICT_MARKERS_PRESENT,
                              msg=f"merge-conflict markers in: {', '.join(bad)}")

        with EditTransaction(str(self.repo), label=label) as tx:
            results = self.sr.run(edit_text) if SearchReplaceApplier.has_directives(edit_text) else []
            if "diff --git" in edit_text:
                r = self.ud.run(edit_text)
                results.append({"ok": r["ok"], "path": "<diff>",
                                "reason": r.get("mode", r.get("stderr", ""))})
            if not all(r["ok"] for r in results):
                bad = next(r for r in results if not r["ok"])
                return EditResult(ok=False, kind=self.classifier.kind_of(bad["reason"]),
                                  msg=bad["reason"], results=results)
            touched = [r["path"] for r in results if r["ok"]]

            self.formatter.run(touched)             # §4.14 cooperate w/ format-on-save

            ok, why = self.gates.pre_flight(touched)
            if not ok:
                return EditResult(ok=False, kind=self.classifier.kind_of(why),
                                  msg=why, touched=touched)

            ok, why = self.gates.tests(touched)
            if not ok:
                return EditResult(ok=False, kind=FailureKind.TEST_FAILURE,
                                  msg=why, touched=touched)

            diff_text = EditTransaction._run(
                ["git", "--no-pager", "diff", "HEAD"], cwd=str(self.repo)).stdout

            if dry_run:
                return EditResult(ok=True, dry_run=True, touched=touched, diff=diff_text)
            tx.commit()

        if self.store is not None:
            self.store.reindex_changed(str(self.repo))      # §1.9 (now a method)
        self.audit.append(self.repo, edit_text, touched, label=label)
        return EditResult(ok=True, touched=touched,
                          diff=diff_text, blast=self.blast.of())

    # ---- with retry + structured-error feedback ----
    def apply_with_retry(self, task: str, *, propose, **kw) -> EditResult:
        last: EditResult | None = None
        for attempt in range(1, self.cfg.max_retries + 1):
            edit_text = propose(task, last_failure=last, attempt=attempt)
            r = self.apply_edit(edit_text, label=f"attempt-{attempt}", **kw)
            if r.ok:
                r.attempts = attempt; return r
            if self.classifier.is_hard(r.kind or ""):
                r.attempts = attempt; return r
            if r.kind == FailureKind.FILE_CHANGED and "read_snapshot" in kw:
                kw["read_snapshot"].clear()
            last = r
        last.attempts = self.cfg.max_retries
        return last
```

### Step 9 — wire it up

```python
def main(repo: str):
    cfg     = PatchConfig()
    store   = ChromaStore(".agent/chroma")                  # §1.7
    sym_idx = AstService(repo_path=repo).build_index(...)   # §3 step 9
    patcher = PatchApplier(cfg, repo, store=store, symbol_index=sym_idx,
                      test_cmd=["pytest", "-q"])

    # Single edit
    r = patcher.apply_edit(edit_text, read_snapshot={"src/a.py": sha},
                           permitted_paths={"src/a.py"})
    print(r)

    # Or LLM-driven retry loop
    propose = lambda task, last_failure, attempt: llm_propose(
        task, last=last_failure, n=attempt)
    print(patcher.apply_with_retry("add a top_k arg", propose=propose,
                                   read_snapshot={"src/a.py": sha},
                                   permitted_paths={"src/a.py"}))
```

### Class-responsibility cheatsheet

| Class                     | Owns                               | Swap when                            |
|---------------------------|------------------------------------|--------------------------------------|
| `PatchConfig`             | All limits + feature flags         | Per-repo / regulated mode            |
| `PatchValidator`          | Static path / size / lockfile guards | Stricter org policy                |
| `FreshnessChecker`        | sha-snapshot drift detection       | Replace with FS watch tokens         |
| `FileStyle` / `FileStyleDetector` | CRLF / BOM / encoding / final-NL | Add `.gitattributes` honor       |
| `AtomicWriter`            | tmp + os.replace + chmod restore   | Swap to fsync-per-file               |
| `EditTransaction`         | git-stash transactional rollback   | Switch to `git worktree` snapshots   |
| `ConflictMarkerScanner`   | Refuse files with `<<<<<<<` markers | Plug in custom merge-state probe   |
| `SearchReplaceApplier`    | SR + fuzzy + idempotent variants   | Add Anthropic `str_replace_editor`   |
| `UnifiedDiffApplier`      | strict → 3way → reject cascade     | Replace with libgit2 bindings        |
| `AstApplier`              | Symbol-anchored splice             | Defer to LSP rename / refactor       |
| `GateRunner`              | syntax→lint→type→tests pipeline    | Add coverage / mutation testing      |
| `FailureClassifier`       | msg → `FailureKind`                | Train on telemetry to add categories |
| `AuditLog`                | Append-only edits.jsonl            | Move to sqlite for indexable queries |
| `Formatter`               | format-on-save coop + hook detect  | Add per-language formatter binaries  |
| `BlastRadius`             | files / lines / paths summary      | Add risk-score from §15 evals        |
| `PatchApplier`            | Orchestration + retry loop         | Wrap behind §9 tool / HTTP           |

`PatchApplier.apply_edit()` is the single function the agent loop calls per
LLM-proposed edit; `apply_with_retry()` integrates the structured
feedback loop without the agent loop having to know about
`FailureKind` at all.

### Class diagram

Top-to-bottom is the lifecycle of one `PatchApplier.apply_edit(edit)` call. Hard
fails short-circuit to `FailureClassifier` → `AuditLog`. `═══` lines
are optional / feature-flagged paths.

```text
                       ┌──────────────────┐
                       │   PatchConfig    │  (frozen, injected)
                       └─────────┬────────┘
                                 │
                                 ▼
                       ┌──────────────────┐
                       │   PatchApplier   │  ── orchestrator / facade
                       └─┬─┬─┬─┬─┬─┬─┬─┬─┘
      ┌──────────────────┘ │ │ │ │ │ │ └─────────────────┐
      │   ┌────────────────┘ │ │ │ │ └──────────────┐    │
      │   │   ┌──────────────┘ │ │ └───────────┐    │    │
      │   │   │   ┌────────────┘ └─────────┐   │    │    │
      ▼   ▼   ▼   ▼                        ▼   ▼    ▼    ▼
  ┌──────────┐ ┌──────────┐ ┌──────────┐  ┌────────────────┐
  │ Patch-   │ │Freshness-│ │ Conflict-│  │ FileStyle-     │
  │Validator │ │ Checker  │ │ Marker-  │  │  Detector      │
  │(path/    │ │(sha drift│ │ Scanner  │  │(.gitattributes,│
  │ size/    │ │ guard)   │ │(<<<<<<<) │  │  CRLF, BOM, NL)│
  │ lockfile)│ │          │ │          │  │                │
  └────┬─────┘ └────┬─────┘ └────┬─────┘  └────────┬───────┘
       │            │            │                 │
       └──── pre-flight gates (any fail → HARD_FAILS) ──┐
                                                        ▼
                                              ┌──────────────────┐
                                              │ EditTransaction  │
                                              │ (git-stash       │
                                              │  rollback scope) │
                                              └────────┬─────────┘
                                                       │ enters tx
                ┌──────────────────────┬───────────────┴──────────┐
                ▼                      ▼                          ▼
   ┌─────────────────────┐  ┌───────────────────┐    ┌───────────────────┐
   │ SearchReplaceApplier│  │ UnifiedDiffApplier│    │   AstApplier      │
   │ (SR + fuzzy +       │  │ (strict→3way→     │    │ (symbol-anchored  │
   │  idempotent)        │  │  reject cascade)  │    │  splice)          │
   └──────────┬──────────┘  └─────────┬─────────┘    └─────────┬─────────┘
              └─────────────┬─────────┴────────────────────────┘
                            ▼
                  ┌────────────────────┐
                  │   AtomicWriter     │  (tmp + os.replace + chmod)
                  └─────────┬──────────┘
                            │ bytes on disk
                            ▼
                  ┌────────────────────┐
                  │    GateRunner      │  syntax → lint → type → tests
                  │ (§3 EditSafetyGate │═══ optional gates per cfg
                  │  + §5 sandbox)     │
                  └─────────┬──────────┘
                            │
                  pass ─────┴───── fail
                    │               │
                    ▼               ▼
            commit tx        ┌──────────────────┐
              + audit        │FailureClassifier │
                             │ msg → FailureKind│
                             └────────┬─────────┘
                                      │ structured failure
                                      ▼
                           ┌────────────────────┐
                           │ EditTransaction    │  rollback
                           │   .abort()         │
                           └────────┬───────────┘
                                    │
                                    ▼
                           ┌────────────────────┐
                           │   apply_with_retry │═══ feeds FailureKind
                           │   (LLM re-propose) │   back to LLM (§9)
                           └────────────────────┘

           ┌────────────────────┐    ┌────────────────────┐
           │      AuditLog      │◀───│   BlastRadius      │  (always logged,
           │ (edits.jsonl)      │    │ (files/lines/paths)│   pass or fail)
           └────────────────────┘    └────────────────────┘

  Legend:  ◇── owns / composes   ──▶ produces / writes   ═══ optional / flagged
```

`PatchApplier` is the only class §9 / the agent loop imports. Every
collaborator above can be swapped per the cheatsheet without touching
the tool-calling layer or the LLM-facing `FailureKind` taxonomy.

## Wiring

Wiring lives in `CLI.__init__` (per [README §Final composition](README.md#final-composition-the-wiring))
— there are **no free functions** in the public API (OOP rule #6).
Default is **100% free / offline**: stdlib `difflib` + `subprocess`
`git apply --check` round-trip; no API key, no service.

```python
# inside CLI.__init__
self.patcher = PatchApplier(
    repo        = self._cfg.repo_root,
    permissions = self.permissions,           # §24
    safety      = self.safety,                # §8
)
self.tools.register(ApplyPatchTool(self.patcher))
self.tools.register(WriteFileTool(self.patcher))
```

`PatchApplier` is the only class outside this module imports;
`ApplyPatchTool` / `WriteFileTool` are thin `Tool` adapters that
delegate to it (mirrors `RagSearchTool` → `RagPipeline` from §2).

