"""safety/command_policy.py — `CommandPolicy` (plan §8 step 2).

Rejects argv vectors whose prefix matches any blocked pattern.  The
matcher is **substring on argv tokens** so ``[\"git\", \"push\"]``
blocks ``[\"git\", \"push\", \"--force\", \"main\"]`` but not the
benign ``[\"git\", \"status\"]``.
"""
from __future__ import annotations

from agent.safety.types import PolicyDenied

# Built-in lethal argvs.  Composable with user-provided blocks.
_DEFAULT_BLOCKED: list[list[str]] = [
    ["rm", "-rf", "/"],
    ["rm", "-rf", "/*"],
    ["rm", "-rf", "~"],
    ["mkfs"],
    ["dd", "if=/dev/zero"],
    ["shutdown"],
    ["reboot"],
    ["git", "push", "--force"],
    ["git", "reset", "--hard"],
    [":(){:|:&};:"],
]


class CommandPolicy:
    """Block known-bad argvs (rm -rf /, git push --force, fork bomb)."""

    def __init__(self, blocked: list[list[str]] | None = None,
                 *, include_defaults: bool = True) -> None:
        bs: list[list[str]] = list(_DEFAULT_BLOCKED) if include_defaults else []
        if blocked:
            bs.extend(list(b) for b in blocked)
        self.blocked = bs

    def check(self, argv: list[str]) -> None:
        if not argv:
            raise PolicyDenied("empty command")
        full = " ".join(argv)
        for pat in self.blocked:
            if not pat:
                continue
            if self._matches(argv, pat) or " ".join(pat) in full:
                raise PolicyDenied(f"command blocked: {' '.join(pat)}",
                                   subject=full)

    @staticmethod
    def _matches(argv: list[str], pat: list[str]) -> bool:
        # Sliding-window prefix match on tokens.
        n, m = len(argv), len(pat)
        if m > n:
            return False
        for i in range(n - m + 1):
            if argv[i : i + m] == pat:
                return True
        return False
