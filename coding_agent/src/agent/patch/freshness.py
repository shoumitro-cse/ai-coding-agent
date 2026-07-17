"""patch/freshness.py — `FreshnessChecker` sha-snapshot drift gate (plan §4.4)."""
from __future__ import annotations

import hashlib
from pathlib import Path


class FreshnessChecker:
    def __init__(self, repo: Path) -> None:
        self.repo = repo

    @staticmethod
    def file_sha(path: Path) -> str:
        return hashlib.blake2b(path.read_bytes(), digest_size=20).hexdigest()

    def run(self, snapshot: dict[str, str]) -> tuple[bool, str]:
        """`snapshot`: {path: sha20} captured when the LLM last read each file."""
        for rel, sha in snapshot.items():
            p = self.repo / rel
            if not p.exists():
                return False, f"file vanished: {rel}"
            if FreshnessChecker.file_sha(p) != sha:
                return False, f"file changed since read: {rel} (re-read and retry)"
        return True, "ok"

    def snapshot(self, paths: list[str]) -> dict[str, str]:
        out: dict[str, str] = {}
        for rel in paths:
            p = self.repo / rel
            if p.exists():
                out[rel] = FreshnessChecker.file_sha(p)
        return out
