"""patch/validator.py — `PatchValidator` static guards (plan §4.3)."""
from __future__ import annotations

import fnmatch
import re
from pathlib import Path

from agent.patch.config import (
    FORBIDDEN_GLOBS,
    FORBIDDEN_PARTS,
    LOCKFILE_NAMES,
    WIN_RESERVED,
    PatchConfig,
)


class PatchValidator:
    DIFF_HEADER = re.compile(r"^diff --git a/(.+?) b/(.+?)$", re.M)
    SR_HEADER   = re.compile(r"^\*\*\* (Edit|New|Delete|Rename): (.+?)$", re.M)
    # Matches the SEARCH section of an SR block, including the degenerate
    # case where the model emits `<<<<<<< SEARCH\n=======` with nothing
    # in between (a common LLM mistake when trying to "create" a file).
    EMPTY_SR_BLOCK = re.compile(
        r"<<<<<<< SEARCH\n(?P<search>.*?)=======", re.S,
    )
    # Captures any content sitting between a `>>>>>>> REPLACE` line and the
    # next `*** Edit/New/Delete/Rename:` header (or EOF). LLMs frequently
    # close an SR block then keep writing code (e.g. `urlpatterns = [...]`)
    # outside the markers — that code is silently dropped by the applier
    # and the file ends up missing definitions, which then trips lint /
    # syntax gates and rolls back. We catch it here instead.
    STRAY_AFTER_REPLACE = re.compile(
        r">>>>>>> REPLACE\n(?P<stray>.*?)(?=^\*\*\* (?:Edit|New|Delete|Rename):|\Z)",
        re.S | re.M,
    )
    # Off-by-one marker typos. The canonical markers are exactly seven `<`
    # and seven `>`. LLMs frequently emit 6 or 8. We surface a precise error
    # instead of the downstream "no recognized edit directives".
    BAD_SEARCH_MARKER  = re.compile(r"^(?P<m><+) ?SEARCH\s*$", re.M)
    BAD_REPLACE_MARKER = re.compile(r"^(?P<m>>+) ?REPLACE\s*$", re.M)

    def __init__(self, cfg: PatchConfig, repo: Path) -> None:
        self.cfg, self.repo = cfg, repo

    # ----- statics -----
    @classmethod
    def parse_touched_paths(cls, patch_text: str) -> list[str]:
        paths = {m.group(2) for m in cls.DIFF_HEADER.finditer(patch_text)}
        paths |= {m.group(2).split(" -> ")[-1].strip()
                  for m in cls.SR_HEADER.finditer(patch_text)}
        return sorted(paths)

    @staticmethod
    def _is_under(child: Path, parent: Path) -> bool:
        try:
            child.resolve().relative_to(parent.resolve())
            return True
        except (ValueError, OSError):
            return False

    # ----- main entry -----
    def run(self, edit_text: str,
            permitted_paths: set[str] | None = None) -> tuple[bool, str]:
        cfg = self.cfg
        if not edit_text.endswith("\n"):
            return False, "patch must end with newline"
        if len(edit_text.encode("utf-8")) > cfg.max_patch_bytes:
            return False, f"patch exceeds {cfg.max_patch_bytes} bytes"

        for m in PatchValidator.EMPTY_SR_BLOCK.finditer(edit_text):
            if not m.group("search").strip():
                return False, "empty SEARCH block"

        # Catch off-by-one SR markers (e.g. `>>>>>> REPLACE` with 6 `>`
        # instead of 7). Without this they slip past the applier and we
        # only see the unhelpful "no recognized edit directives".
        for m in PatchValidator.BAD_SEARCH_MARKER.finditer(edit_text):
            if len(m.group("m")) != 7:
                return False, (
                    f"bad SEARCH marker: got {len(m.group('m'))} '<' "
                    "characters, expected exactly 7 ('<<<<<<< SEARCH')"
                )
        for m in PatchValidator.BAD_REPLACE_MARKER.finditer(edit_text):
            if len(m.group("m")) != 7:
                return False, (
                    f"bad REPLACE marker: got {len(m.group('m'))} '>' "
                    "characters, expected exactly 7 ('>>>>>>> REPLACE')"
                )

        for m in PatchValidator.STRAY_AFTER_REPLACE.finditer(edit_text):
            stray = m.group("stray")
            # Allow blank lines between blocks; reject anything else.
            if stray.strip():
                # Show the first stray line so the model knows what to fix.
                first = next(
                    (ln for ln in stray.splitlines() if ln.strip()), ""
                )
                snippet = first[:80] + ("..." if len(first) > 80 else "")
                return False, (
                    "content after '>>>>>>> REPLACE' is outside any SR block "
                    f"and will be dropped: {snippet!r}. Wrap it in its own "
                    "'<<<<<<< SEARCH ... ======= ... >>>>>>> REPLACE' block, "
                    "or include it on the REPLACE side of the preceding block."
                )

        paths = PatchValidator.parse_touched_paths(edit_text)
        if not paths:
            return False, "no edit headers found"
        if len(paths) > cfg.max_files_per_patch:
            return False, f"patch touches {len(paths)} files (max {cfg.max_files_per_patch})"

        repo = self.repo.resolve()
        for p in paths:
            target = repo / p
            if not PatchValidator._is_under(target, repo):
                return False, f"path escapes repo: {p}"
            rel_parts = Path(p).parts
            if any(part in FORBIDDEN_PARTS for part in rel_parts):
                return False, f"refusing to patch forbidden path: {p}"
            if Path(p).name in LOCKFILE_NAMES:
                return False, f"refusing to patch lockfile: {p}"
            if any(fnmatch.fnmatch(Path(p).name, g) for g in FORBIDDEN_GLOBS):
                return False, f"refusing to patch sensitive file: {p}"
            stem = Path(p).stem.upper()
            if stem in WIN_RESERVED:
                return False, f"refusing reserved filename: {p}"
            if permitted_paths is not None and p not in permitted_paths:
                return False, f"file not in retrieval set: {p}"
        return True, "ok"
