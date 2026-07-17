"""safety/path_policy.py — `PathPolicy` (plan §8 step 1).

Containment + symlink-escape + .git internals guard.  Raises
:class:`PolicyDenied` on the first failure.
"""
from __future__ import annotations

from pathlib import Path

from agent.safety.types import PolicyDenied

# Always-blocked path fragments (relative to the repo root).
_BLOCKED_PREFIXES: tuple[str, ...] = (
    ".git/", ".env", "secrets/",
)


class PathPolicy:
    """Reject paths outside repo_root, symlink escapes, .git internals."""

    def __init__(self, repo_root: str | Path,
                 *, extra_blocked: tuple[str, ...] = ()) -> None:
        self.root = Path(repo_root).resolve()
        self._blocked = tuple(_BLOCKED_PREFIXES) + tuple(extra_blocked)

    def check(self, path: str | Path) -> Path:
        """Resolve *path* and confirm it sits inside the repo. Returns the
        resolved absolute Path; raises :class:`PolicyDenied` otherwise."""
        if path is None or str(path) == "":
            raise PolicyDenied("empty path", subject=str(path))
        p = Path(path)
        candidate = p if p.is_absolute() else (self.root / p)
        try:
            resolved = candidate.resolve()
        except OSError as e:
            raise PolicyDenied(f"cannot resolve path: {e}",
                               subject=str(path)) from e
        if resolved != self.root and self.root not in resolved.parents:
            raise PolicyDenied(f"path escapes repo root: {path}",
                               subject=str(path))
        try:
            rel = resolved.relative_to(self.root).as_posix()
        except ValueError:
            rel = str(path)
        for bad in self._blocked:
            if rel == bad.rstrip("/") or rel.startswith(bad):
                raise PolicyDenied(f"path is blocked: {bad}",
                                   subject=str(path))
        return resolved
