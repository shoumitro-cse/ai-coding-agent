"""patch/file_style.py — per-file CRLF / BOM / encoding / final-newline detection (plan §4.5)."""
from __future__ import annotations

import codecs
import fnmatch
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass
class FileStyle:
    line_ending:   str    # "\n" or "\r\n"
    bom:           bytes
    encoding:      str
    final_newline: bool

    # ----- byte-sniffing statics -----
    @staticmethod
    def detect_line_ending(raw: bytes) -> str:
        crlf = raw.count(b"\r\n")
        lf   = raw.count(b"\n") - crlf
        if crlf == 0 and lf == 0:
            return os.linesep
        return "\r\n" if crlf >= lf else "\n"

    @staticmethod
    def detect_bom(raw: bytes) -> tuple[bytes, str]:
        for bom, enc in (
            (codecs.BOM_UTF8,     "utf-8-sig"),
            (codecs.BOM_UTF16_LE, "utf-16-le"),
            (codecs.BOM_UTF16_BE, "utf-16-be"),
        ):
            if raw.startswith(bom):
                return bom, enc
        return b"", "utf-8"

    @staticmethod
    def detect_final_newline(raw: bytes) -> bool:
        return raw.endswith(b"\n") or raw.endswith(b"\r\n")

    # ----- factories -----
    @classmethod
    def of(cls, path: Path) -> "FileStyle":
        raw = path.read_bytes()
        bom, enc = cls.detect_bom(raw)
        return cls(
            line_ending   = cls.detect_line_ending(raw),
            bom           = bom,
            encoding      = enc,
            final_newline = cls.detect_final_newline(raw),
        )

    @classmethod
    def default(cls) -> "FileStyle":
        return cls("\n", b"", "utf-8", True)

    # ----- encoding -----
    def normalize(self, text: str) -> bytes:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        if self.line_ending == "\r\n":
            text = text.replace("\n", "\r\n")
        if self.final_newline and not text.endswith(("\n", "\r\n")):
            text += self.line_ending
        body = text.encode(self.encoding.replace("-sig", ""), errors="strict")
        return self.bom + body


class FileStyleDetector:
    """Honors `.gitattributes` (eol=lf|crlf) over raw byte sniffing (plan §4.5)."""

    def __init__(self, repo: Path | None = None) -> None:
        self.repo  = repo
        self._attrs: dict[str, dict[str, str]] = self._load_attrs() if repo else {}

    def _load_attrs(self) -> dict:
        f = (self.repo / ".gitattributes") if self.repo else None
        if not f or not f.exists():
            return {}
        out: dict[str, dict[str, str]] = {}
        for line in f.read_text("utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if not parts:
                continue
            pat, *attrs = parts
            out[pat] = dict(
                (a.split("=", 1) if "=" in a else (a, "true"))
                for a in attrs
            )
        return out

    def _attr_for(self, rel: str) -> dict:
        for pat, attrs in self._attrs.items():
            if fnmatch.fnmatch(rel, pat):
                return attrs
        return {}

    def of(self, path: Path) -> FileStyle:
        style = FileStyle.of(path) if path.exists() else FileStyle.default()
        if not self.repo:
            return style
        try:
            rel = str(Path(path).resolve().relative_to(self.repo.resolve()))
        except ValueError:
            return style
        attrs = self._attr_for(rel)
        eol = attrs.get("eol")
        if   eol == "lf":   style.line_ending = "\n"
        elif eol == "crlf": style.line_ending = "\r\n"
        return style
