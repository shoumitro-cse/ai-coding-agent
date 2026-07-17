"""patch/audit.py — `AuditLog` append-only edits.jsonl (plan §4.13)."""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path


class AuditLog:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    @staticmethod
    def _git_head(repo: Path) -> str:
        try:
            r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(repo),
                               capture_output=True, text=True)
            return r.stdout.strip()
        except Exception:
            return ""

    def append(self, repo: Path, edit_text: str, touched: list[str],
               *, label: str = "") -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        rec = {
            "ts":        time.time(),
            "label":     label,
            "head":      AuditLog._git_head(repo),
            "touched":   touched,
            "patch_sha": hashlib.blake2b(edit_text.encode("utf-8"),
                                         digest_size=10).hexdigest(),
            "patch":     edit_text,
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
