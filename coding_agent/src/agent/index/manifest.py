"""index/manifest.py — `Manifest` + git-aware fast-skip (plan §1.9).

Three levels of fast-path, cheapest first:

1. Git fast-skip — `HEAD` unchanged + clean worktree → done.
2. mtime+size match → skip hashing the file body.
3. content sha match → mtime changed but bytes didn't (touch / format-on-save
   with no edit) → skip embedding.

A crash mid-write leaves the previous manifest intact (atomic
rename). A version / model swap forces a full rebuild on next call —
silently mixing 384-dim and 768-dim vectors is the kind of bug you
spot only after a release.

Per the OOP rule (no free helpers in the public namespace), every
former module-level helper (``_git``, ``git_head``, ``worktree_clean``,
``file_state_for``, ``diff_against``) is now a ``@classmethod`` /
``@staticmethod`` on :class:`Manifest`.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from agent.index.types import ChunkRecord


class Manifest:
    """Persisted ``{path → {mtime_ns, size, sha}}`` + meta. Atomic writes.

    Owns the git fast-skip helpers and the file-state diff so callers
    never need a free helper from this module.
    """

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

    # ----- persistence ------------------------------------------------

    def load(self) -> dict:
        if not self.path.exists():
            return {"_meta": {}, "files": {}}
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"_meta": {}, "files": {}}

    def save(self, *, head: str | None, files: dict[str, dict],
             index_version: int, embed_model: str) -> None:
        ChunkRecord.atomic_write(self.path, json.dumps({
            "_meta": {
                "head": head,
                "index_version": index_version,
                "embed_model":   embed_model,
            },
            "files": files,
        }))

    # ----- git helpers (static) --------------------------------------

    @staticmethod
    def _git(*args: str, cwd: Path, timeout: float = 5.0) -> str:
        if shutil.which("git") is None:
            return ""
        try:
            out = subprocess.run(
                ["git", *args], cwd=str(cwd),
                capture_output=True, text=True, timeout=timeout, check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return ""
        return (out.stdout or "").strip()

    @classmethod
    def git_head(cls, repo: Path) -> str | None:
        h = cls._git("rev-parse", "HEAD", cwd=repo)
        return h or None

    @classmethod
    def worktree_clean(cls, repo: Path) -> bool:
        return cls._git("status", "--porcelain", cwd=repo) == ""

    # ----- file-state helpers ----------------------------------------

    @staticmethod
    def file_state_for(repo: Path, paths) -> dict[str, dict]:
        """Build a ``{rel → {mtime_ns,size,sha}}`` map for a path iterable."""
        out: dict[str, dict] = {}
        for p in paths:
            try:
                st = p.stat()
                text = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            rel = str(p.relative_to(repo))
            out[rel] = {
                "mtime_ns": st.st_mtime_ns,
                "size":     st.st_size,
                "sha":      ChunkRecord.hash_content(text),
            }
        return out

    @staticmethod
    def diff_against(old_files: dict, new_files: dict
                     ) -> tuple[list[str], list[str], list[tuple[str, str]]]:
        """Return ``(changed_rels, deleted_rels, renames)``. ``renames`` is a
        list of ``(old_rel, new_rel)`` pairs detected via shared content sha
        (old path gone + same sha appears under a fresh path)."""
        changed: list[str] = []
        for rel, cur in new_files.items():
            prev = old_files.get(rel)
            if prev is None:
                changed.append(rel); continue
            if (prev["mtime_ns"], prev["size"]) == (cur["mtime_ns"], cur["size"]):
                continue
            if prev["sha"] != cur["sha"]:
                changed.append(rel)

        deleted = [rel for rel in old_files if rel not in new_files]

        sha_to_new = {cur["sha"]: rel for rel, cur in new_files.items()
                      if rel not in old_files}
        renames: list[tuple[str, str]] = []
        for rel in deleted:
            twin = sha_to_new.get(old_files[rel]["sha"])
            if twin and twin != rel:
                renames.append((rel, twin))

        rename_olds = {old for old, _ in renames}
        rename_news = {new for _, new in renames}
        deleted = [r for r in deleted if r not in rename_olds]
        changed = [r for r in changed if r not in rename_news]
        return changed, deleted, renames


__all__ = ["Manifest"]
