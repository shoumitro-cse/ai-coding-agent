"""patch — class-only public API (plan §4 OOP requirements)."""
from agent.patch.apply import ApplyResult, PatchApplier
from agent.patch.ast_apply import AstApplier
from agent.patch.atomic import AtomicWriter
from agent.patch.audit import AuditLog
from agent.patch.blast import BlastRadius
from agent.patch.config import (
    EditResult,
    FailureClassifier,
    FailureKind,
    HARD_FAILS,
    PatchConfig,
)
from agent.patch.conflict import ConflictMarkerScanner
from agent.patch.file_style import FileStyle, FileStyleDetector
from agent.patch.formatters import Formatter
from agent.patch.freshness import FreshnessChecker
from agent.patch.gates import GateRunner
from agent.patch.revert import StashRevert
from agent.patch.search_replace import SearchReplaceApplier
from agent.patch.transaction import EditTransaction
from agent.patch.unified_diff import FilePatch, UnifiedDiff
from agent.patch.unified_diff_apply import UnifiedDiffApplier
from agent.patch.validator import PatchValidator

__all__ = [
    "PatchApplier", "ApplyResult", "PatchConfig", "EditResult",
    "FailureKind", "FailureClassifier", "HARD_FAILS",
    "AtomicWriter",
    "AstApplier",
    "AuditLog", "BlastRadius",
    "ConflictMarkerScanner",
    "FileStyle", "FileStyleDetector",
    "Formatter",
    "FreshnessChecker",
    "GateRunner",
    "StashRevert",
    "SearchReplaceApplier",
    "EditTransaction",
    "UnifiedDiff", "FilePatch", "UnifiedDiffApplier",
    "PatchValidator",
]
