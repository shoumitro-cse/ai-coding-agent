"""patch/search_replace.py — `SearchReplaceApplier` (plan §4.8.1, §4.15, §4.16)."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

from agent.patch.atomic import AtomicWriter
from agent.patch.config import PatchConfig
from agent.patch.file_style import FileStyle


class SearchReplaceApplier:
    """SR / fuzzy / idempotent variants + edit-pack directive parser."""

    SR_BLOCK = re.compile(
        r"\*\*\* Edit: (?P<path>.+?)\n"
        r"<<<<<<< SEARCH\n(?P<search>.*?)\n=======\n(?P<replace>.*?)\n>>>>>>> REPLACE",
        re.S,
    )
    NEW_BLOCK = re.compile(
        r"\*\*\* New: (?P<path>.+?)\n>>>>>>> REPLACE\n(?P<body>.*?)(?=\n\*\*\* |\Z)",
        re.S,
    )
    DELETE_DIRECTIVE = re.compile(r"^\*\*\* Delete: (?P<path>.+)$", re.M)
    RENAME_DIRECTIVE = re.compile(r"^\*\*\* Rename: (?P<old>.+?) -> (?P<new>.+)$", re.M)

    _WS = re.compile(r"[ \t]+")

    def __init__(self, cfg: PatchConfig, repo: Path) -> None:
        self.cfg, self.repo = cfg, repo

    # ----- statics -----
    @classmethod
    def has_directives(cls, text: str) -> bool:
        return bool(cls.SR_BLOCK.search(text)
                    or cls.NEW_BLOCK.search(text)
                    or cls.DELETE_DIRECTIVE.search(text)
                    or cls.RENAME_DIRECTIVE.search(text))

    @classmethod
    def _ws_normal(cls, s: str) -> str:
        return "\n".join(cls._WS.sub(" ", line).rstrip() for line in s.splitlines())

    # ----- one-block strategies -----
    @staticmethod
    def apply_strict(repo: Path, rel: str, search: str, replace: str) -> dict:
        p = repo / rel
        if not p.exists():
            return {"ok": False, "path": rel, "reason": "file-missing"}
        style = FileStyle.of(p)
        src   = p.read_bytes().decode(style.encoding, errors="strict")
        needle = search.replace("\r\n", "\n")
        hay    = src.replace("\r\n", "\n")
        count  = hay.count(needle)
        if count == 0:
            return {"ok": False, "path": rel, "reason": "search-not-found"}
        if count > 1:
            return {"ok": False, "path": rel,
                    "reason": f"search-ambiguous-{count}-matches"}
        new_body = hay.replace(needle, replace.replace("\r\n", "\n"), 1)
        AtomicWriter.write_text(p, new_body, style=style)
        return {"ok": True, "path": rel, "reason": "applied"}

    @classmethod
    def apply_fuzzy(cls, repo: Path, rel: str, search: str, replace: str) -> dict:
        strict = cls.apply_strict(repo, rel, search, replace)
        if strict["ok"] or strict["reason"] != "search-not-found":
            return strict
        p = repo / rel
        style = FileStyle.of(p)
        src = p.read_bytes().decode(style.encoding, errors="strict")
        needle_n  = cls._ws_normal(search.replace("\r\n", "\n"))
        src_lines = src.replace("\r\n", "\n").splitlines()
        n = len(search.replace("\r\n", "\n").splitlines())
        if n == 0:
            return strict
        matches: list[int] = []
        for i in range(0, len(src_lines) - n + 1):
            window = "\n".join(src_lines[i:i + n])
            if cls._ws_normal(window) == needle_n:
                matches.append(i)
        if not matches:
            return {"ok": False, "path": rel, "reason": "search-not-found"}
        if len(matches) > 1:
            return {"ok": False, "path": rel,
                    "reason": f"search-ambiguous-{len(matches)}-matches"}
        i = matches[0]
        new_body = "\n".join(src_lines[:i] + [replace] + src_lines[i + n:])
        AtomicWriter.write_text(p, new_body, style=style)
        return {"ok": True, "path": rel, "reason": "applied-fuzzy-ws"}

    @classmethod
    def apply_idempotent(cls, repo: Path, rel: str, search: str, replace: str) -> dict:
        r = cls.apply_strict(repo, rel, search, replace)
        if r["ok"] or r["reason"] != "search-not-found":
            return r
        p = repo / rel
        if not p.exists():
            return r
        body = p.read_text(encoding="utf-8", errors="replace")
        if replace.strip() and replace in body:
            return {"ok": True, "path": rel, "reason": "already-applied"}
        return r

    # ----- variant selector -----
    def _select_apply(self):
        cfg, repo, cls = self.cfg, self.repo, type(self)
        if cfg.idempotent and cfg.fuzzy_search:
            def apply(rel, search, replace):
                r = cls.apply_strict(repo, rel, search, replace)
                if r["ok"]:
                    return r
                if r["reason"] == "search-not-found":
                    fuzzy = cls.apply_fuzzy(repo, rel, search, replace)
                    if fuzzy["ok"] or fuzzy["reason"] != "search-not-found":
                        return fuzzy
                    return cls.apply_idempotent(repo, rel, search, replace)
                return r
            return apply
        if cfg.fuzzy_search:
            return lambda rel, s, x: cls.apply_fuzzy(repo, rel, s, x)
        if cfg.idempotent:
            return lambda rel, s, x: cls.apply_idempotent(repo, rel, s, x)
        return lambda rel, s, x: cls.apply_strict(repo, rel, s, x)

    # ----- main entry: parse the edit-pack and dispatch -----
    def run(self, edit_text: str) -> list[dict]:
        sr_apply = self._select_apply()
        repo = self.repo
        out: list[dict] = []
        for m in SearchReplaceApplier.SR_BLOCK.finditer(edit_text):
            out.append(sr_apply(m.group("path").strip(),
                                m.group("search"), m.group("replace")))
        for m in SearchReplaceApplier.NEW_BLOCK.finditer(edit_text):
            rel = m.group("path").strip()
            p = repo / rel
            if p.exists():
                out.append({"ok": False, "path": rel, "reason": "exists"})
                continue
            AtomicWriter.write_text(p, m.group("body"))
            out.append({"ok": True, "path": rel, "reason": "created"})
        for m in SearchReplaceApplier.DELETE_DIRECTIVE.finditer(edit_text):
            rel = m.group("path").strip()
            r = subprocess.run(["git", "rm", "-f", "--", rel],
                               cwd=str(repo), capture_output=True, text=True)
            ok = r.returncode == 0
            out.append({"ok": ok, "path": rel,
                        "reason": "deleted" if ok else f"delete-failed: {r.stderr.strip()}"})
        for m in SearchReplaceApplier.RENAME_DIRECTIVE.finditer(edit_text):
            old, new = m.group("old").strip(), m.group("new").strip()
            r = subprocess.run(["git", "mv", "--", old, new],
                               cwd=str(repo), capture_output=True, text=True)
            ok = r.returncode == 0
            out.append({"ok": ok, "path": new,
                        "reason": f"renamed-from-{old}" if ok
                                  else f"rename-failed: {r.stderr.strip()}"})
        return out
