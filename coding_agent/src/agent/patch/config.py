"""patch/config.py — `PatchConfig`, `EditResult`, `FailureKind`. See plan §4 step 0 + §4.10."""
from __future__ import annotations

from dataclasses import dataclass, field

MAX_PATCH_BYTES     = 1_000_000
MAX_FILES_PER_PATCH = 50

LOCKFILE_NAMES = {
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml",
    "poetry.lock", "Pipfile.lock", "uv.lock", "Cargo.lock",
    "go.sum", "composer.lock", "Gemfile.lock",
}
FORBIDDEN_PARTS = {".git", ".github/workflows", ".gitlab", ".circleci",
                   "node_modules", "vendor", "dist", "build", ".venv"}
FORBIDDEN_GLOBS = (".env", ".env.*", "*.pem", "*.key", "id_rsa*",
                   "*.p12", "*.pfx", "*.crt", "*.cer")
WIN_RESERVED = {"CON", "PRN", "AUX", "NUL",
                *(f"COM{i}" for i in range(1, 10)),
                *(f"LPT{i}" for i in range(1, 10))}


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
    kind:      str | None  = None
    msg:       str | None  = None
    touched:   list[str]   = field(default_factory=list)
    diff:      str | None  = None
    blast:     dict | None = None
    attempts:  int         = 1
    dry_run:   bool        = False
    results:   list[dict]  = field(default_factory=list)


class FailureKind:
    SEARCH_NOT_FOUND         = "search_not_found"
    SEARCH_AMBIGUOUS         = "search_ambiguous"
    PATCH_DRIFT              = "patch_drift"
    PATH_HALLUCINATED        = "path_hallucinated"
    PATH_ESCAPE              = "path_escape"
    PATH_FORBIDDEN           = "path_forbidden"
    LOCKFILE_PROTECTED       = "lockfile_protected"
    CONFLICT_MARKERS_PRESENT = "conflict_markers_present"
    FILE_CHANGED             = "file_changed"
    FILE_MISSING             = "file_missing"
    FILE_EXISTS              = "file_exists"
    SYNTAX_ERROR             = "syntax_error"
    LINT_ERROR               = "lint_error"
    TYPE_ERROR               = "type_error"
    TEST_FAILURE             = "test_failure"
    GATE_TIMEOUT             = "gate_timeout"
    PERMISSION_DENIED        = "permission_denied"
    UNKNOWN                  = "unknown"


HARD_FAILS = {
    FailureKind.PATH_ESCAPE,
    FailureKind.PATH_FORBIDDEN,
    FailureKind.LOCKFILE_PROTECTED,
    FailureKind.CONFLICT_MARKERS_PRESENT,
    FailureKind.PERMISSION_DENIED,
}


class FailureClassifier:
    """Map a free-form failure string to a `FailureKind` (§4.10)."""

    _REASON_MAP = {
        "file-missing":     FailureKind.FILE_MISSING,
        "exists":           FailureKind.FILE_EXISTS,
        "search-not-found": FailureKind.SEARCH_NOT_FOUND,
    }

    @classmethod
    def classify(cls, msg: str) -> str:
        m = (msg or "").lower()
        for k, v in cls._REASON_MAP.items():
            if k in m: return v
        if "search-ambiguous"  in m: return FailureKind.SEARCH_AMBIGUOUS
        if "path escapes"      in m: return FailureKind.PATH_ESCAPE
        if "forbidden"         in m: return FailureKind.PATH_FORBIDDEN
        if "lockfile"          in m: return FailureKind.LOCKFILE_PROTECTED
        if "conflict-marker"   in m or "merge-conflict" in m:
            return FailureKind.CONFLICT_MARKERS_PRESENT
        if "changed since read" in m or "vanished" in m:
            return FailureKind.FILE_CHANGED
        if "syntaxerror"       in m: return FailureKind.SYNTAX_ERROR
        if "ruff"              in m: return FailureKind.LINT_ERROR
        if "mypy" in m or "tsc" in m: return FailureKind.TYPE_ERROR
        if "timeout"           in m: return FailureKind.GATE_TIMEOUT
        if "permission"        in m: return FailureKind.PERMISSION_DENIED
        return FailureKind.UNKNOWN

    def kind_of(self, msg: str) -> str: return FailureClassifier.classify(msg)
    def is_hard(self, kind: str) -> bool: return kind in HARD_FAILS
