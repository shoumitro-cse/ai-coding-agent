"""patch/revert.py — `StashRevert`. Restores files from `PatchApplier`'s backup dir."""
from __future__ import annotations

import shutil
from pathlib import Path


class StashRevert:
    def __init__(self, repo_root: Path, backup_dir: Path) -> None:
        self._root = Path(repo_root).resolve()
        self._backup_dir = Path(backup_dir)

    def revert(self, paths: list[str]) -> list[str]:
        restored: list[str] = []
        for rel in paths:
            b = self._backup_dir / rel
            if b.exists():
                dst = self._root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(b, dst)
                restored.append(rel)
        return restored
