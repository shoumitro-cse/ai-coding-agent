"""safety/gate.py — `SafetyGate` (plan §8 step 5).

Single decision point every Tool.run() must pass through.  Composes the
plan §8 sub-policies (PathPolicy, CommandPolicy, RateLimiter, AuditLog)
**plus** the existing PermissionPolicy + IgnoreMatcher used by the rest
of the codebase.

Constructor is backward-compatible:

* Legacy (still used by ``cli.py`` and existing tools):
    ``SafetyGate(policy, ignore, repo_root)``
* New (plan §8):
    ``SafetyGate(policy, ignore, repo_root, *, cfg=SafetyConfig(...))``

Either form gives you ``check_path()`` / ``check_command()`` returning
:class:`GateDecision` (legacy) and ``check_write()`` / ``check_tool()``
raising :class:`PolicyDenied` (new).  All decisions — allow or deny —
are written to :class:`AuditLog`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from agent.safety.audit import AuditLog
from agent.safety.command_policy import CommandPolicy
from agent.safety.ignore import IgnoreMatcher
from agent.safety.path_policy import PathPolicy
from agent.safety.permissions import Mode, PermissionPolicy
from agent.safety.rate_limiter import RateLimiter
from agent.safety.types import PolicyDenied, SafetyConfig


@dataclass
class GateDecision:
    allow:  bool
    reason: str = ""


class SafetyGate:
    """Front gate every Tool.run() must pass."""

    def __init__(self, policy: PermissionPolicy, ignore: IgnoreMatcher,
                 repo_root: Path | str, *,
                 cfg: SafetyConfig | None = None,
                 audit: AuditLog | None = None) -> None:
        self._policy = policy
        self._ignore = ignore
        self._root = Path(repo_root).resolve()
        self._cfg = cfg or SafetyConfig(
            repo_root=str(self._root),
            blocked_argvs=[list(c.split()) for c in policy.deny_commands],
        )
        self._path_pol = PathPolicy(self._root)
        self._cmd_pol  = CommandPolicy(self._cfg.blocked_argvs)
        self._rate     = RateLimiter(self._cfg)
        self._audit    = audit or AuditLog(self._cfg.audit_path)

    # ------------------------------------------------------------------
    # Legacy API — preserved for existing tools / tests.
    # ------------------------------------------------------------------

    def check_path(self, rel_path: str) -> GateDecision:
        if self._policy.mode == Mode.READ_ONLY:
            return self._deny("path", rel_path, "policy is read_only")
        try:
            self._path_pol.check(rel_path)
        except PolicyDenied as e:
            return self._deny("path", rel_path, e.reason)
        if self._ignore.matches(rel_path):
            return self._deny("path", rel_path,
                              f"path matches ignore rules: {rel_path}")
        for d in self._policy.deny_paths:
            if rel_path.startswith(d):
                return self._deny("path", rel_path,
                                  f"path denied by policy: {d}")
        return self._allow("path", rel_path)

    def check_command(self, cmdline: str) -> GateDecision:
        if self._policy.mode != Mode.EDIT_AND_RUN:
            return self._deny(
                "command", cmdline,
                f"command exec disabled in mode={self._policy.mode.value}")
        for bad in self._policy.deny_commands:
            if bad in cmdline:
                return self._deny("command", cmdline,
                                  f"command contains denied substring: {bad!r}")
        try:
            self._cmd_pol.check(cmdline.split())
        except PolicyDenied as e:
            return self._deny("command", cmdline, e.reason)
        return self._allow("command", cmdline)

    # ------------------------------------------------------------------
    # New API (plan §8 step 5) — raises PolicyDenied.
    # ------------------------------------------------------------------

    def check_write(self, path: str, n_bytes: int) -> None:
        d = self.check_path(path)
        if not d.allow:
            raise PolicyDenied(d.reason, subject=path)
        self._rate.note_write(n_bytes)

    def check_tool(self, tool: str, args: dict | None = None) -> None:
        self._rate.note_call(tool)
        self._audit.record(tool, args or {}, "allow", "")

    # -- introspection -------------------------------------------------

    @property
    def rate(self) -> RateLimiter:
        return self._rate

    @property
    def audit(self) -> AuditLog:
        return self._audit

    @property
    def repo_root(self) -> Path:
        return self._root

    # -- internal ------------------------------------------------------

    def _allow(self, kind: str, subject: str) -> GateDecision:
        self._audit.record(kind, {"subject": subject}, "allow", "")
        return GateDecision(True)

    def _deny(self, kind: str, subject: str, reason: str) -> GateDecision:
        self._audit.record(kind, {"subject": subject}, "deny", reason)
        return GateDecision(False, reason)
