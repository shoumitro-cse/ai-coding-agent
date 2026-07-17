"""safety/permissions.py — `PermissionPolicy` (plan section 24).

Three cooperating classes feed a single ``PermissionPolicy.decide(tool,
file_arg, user_confirmed)`` entry point used by :class:`SafetyGate` (§8):

* :class:`PermissionRule` / :class:`PermissionDecision` — wire format
* :class:`AgentignoreMatcher` — `.agentignore` glob spec; hides files
  from the agent (stricter than redaction)
* :class:`RuleMatcher` — ordered allow/ask/deny rules + auto-mode TTL

Back-compat: the existing dataclass-style :class:`PermissionPolicy`
(``mode``, ``deny_paths``, ``deny_commands``, …) keeps the same fields
that ``SafetyGate``, ``cli.py`` and the existing test suite pass in.
The new fields ``rules`` / ``repo`` / ``ignore`` default to empty so old
constructions continue to work unchanged.
"""
from __future__ import annotations

import fnmatch
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Iterable


class Mode(str, Enum):
    READ_ONLY    = "read_only"
    EDIT         = "edit"
    EDIT_AND_RUN = "edit_and_run"


# ---------------------------------------------------------------------------
# Wire format
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PermissionRule:
    tool:      str  = "*"          # glob: "apply_*", "run_command", "*"
    file_glob: str  = ""           # "" = all files
    decision:  str  = "ask"        # "allow" | "ask" | "deny"
    ttl_sec:   int  = 0


@dataclass(frozen=True)
class PermissionDecision:
    allow:  bool
    reason: str = ""


# ---------------------------------------------------------------------------
# AgentignoreMatcher
# ---------------------------------------------------------------------------
class AgentignoreMatcher:
    """Apply ``.agentignore`` glob spec to file paths.

    Uses :mod:`pathspec` when available; falls back to :mod:`fnmatch` so
    the safety layer always works without the optional dep.
    """

    def __init__(self, repo: str | Path = ".", *, patterns: Iterable[str] | None = None) -> None:
        self._repo = Path(repo)
        if patterns is None:
            f = self._repo / ".agentignore"
            patterns = []
            if f.is_file():
                patterns = [
                    line.strip() for line in f.read_text().splitlines()
                    if line.strip() and not line.lstrip().startswith("#")
                ]
        self._patterns = list(patterns or [])
        self._spec = None
        try:
            import pathspec  # type: ignore
            self._spec = pathspec.PathSpec.from_lines("gitwildmatch", self._patterns)
        except Exception:
            self._spec = None

    @property
    def patterns(self) -> list[str]:
        return list(self._patterns)

    def is_visible(self, file: str) -> bool:
        if not file:
            return True
        rel = file.replace("\\", "/")
        if self._spec is not None:
            return not self._spec.match_file(rel)
        for pat in self._patterns:
            if fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(rel, pat.rstrip("/") + "/*"):
                return False
        return True


# ---------------------------------------------------------------------------
# RuleMatcher
# ---------------------------------------------------------------------------
class RuleMatcher:
    """Match (tool, file) against ordered rules + auto-mode TTL."""

    def __init__(
        self,
        rules: Iterable[PermissionRule] | None = None,
        *,
        clock=time.time,
    ) -> None:
        self.rules: list[PermissionRule] = list(rules or [])
        self._clock = clock
        self.auto_until: float = 0.0

    def grant_auto(self, ttl_sec: int) -> None:
        self.auto_until = self._clock() + max(0, int(ttl_sec))

    def auto_active(self) -> bool:
        return self._clock() < self.auto_until

    def match(self, tool: str, file: str = "") -> PermissionDecision:
        for r in self.rules:
            if not self._glob(r.tool, tool):
                continue
            if r.file_glob and not self._glob(r.file_glob, file):
                continue
            if r.decision == "allow":
                return PermissionDecision(True, f"rule:{r.tool}->allow")
            if r.decision == "deny":
                return PermissionDecision(False, f"rule:{r.tool}->deny")
            # "ask" → bubble up; auto-mode may rescue.
            if self.auto_active():
                return PermissionDecision(True, "auto-mode")
            return PermissionDecision(False, f"rule:{r.tool}->ask")
        # No rule matched → safe default = allow (§8 still gates separately).
        return PermissionDecision(True, "no-rule")

    @staticmethod
    def _glob(pattern: str, value: str) -> bool:
        return fnmatch.fnmatchcase(value, pattern) if pattern else False


# ---------------------------------------------------------------------------
# PermissionPolicy (orchestrator + legacy dataclass)
# ---------------------------------------------------------------------------
@dataclass
class PermissionPolicy:
    """Per-tool allow/ask/deny policy.

    Legacy dataclass fields (used by §8 ``SafetyGate``) are preserved.
    The §24 class-based API (``rules`` + ``decide(tool, ...)``) is added
    on top so old call sites keep working unchanged.
    """

    mode:           Mode             = Mode.EDIT
    allow_network:  bool             = False
    allow_paths:    tuple[str, ...]  = ()
    deny_paths:     tuple[str, ...]  = (".git/", ".env", "secrets/")
    deny_commands:  tuple[str, ...]  = (
        "rm -rf /", "mkfs", "dd if=", ":(){:|:&};:", "shutdown", "reboot",
    )
    extra:          dict             = field(default_factory=dict)
    # §24 additions
    rules:          tuple[PermissionRule, ...] = ()
    repo:           str              = "."

    def __post_init__(self) -> None:
        # Lazily build the matchers once per policy instance.
        object.__setattr__(self, "_matcher", RuleMatcher(self.rules))
        object.__setattr__(self, "_ignorer", AgentignoreMatcher(self.repo))

    # ---- §24 API ------------------------------------------------------
    @property
    def matcher(self) -> RuleMatcher:
        return self._matcher          # type: ignore[attr-defined]

    @property
    def ignorer(self) -> AgentignoreMatcher:
        return self._ignorer          # type: ignore[attr-defined]

    def grant_auto(self, ttl_sec: int) -> None:
        self.matcher.grant_auto(ttl_sec)

    def decide(
        self,
        tool: str,
        file_arg: str = "",
        *,
        user_confirmed: bool = False,
    ) -> bool:
        """Front gate for every ``Tool.run()``; returns True iff allowed."""
        if file_arg and not self.ignorer.is_visible(file_arg):
            return False
        d = self.matcher.match(tool, file_arg)
        if d.allow:
            return True
        if user_confirmed:
            return True
        return False


__all__ = [
    "Mode",
    "PermissionRule",
    "PermissionDecision",
    "AgentignoreMatcher",
    "RuleMatcher",
    "PermissionPolicy",
]
