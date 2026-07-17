"""ast_layer/docstrings.py — `DocstringExtractor` + per-language strippers (§3.6.2)."""
from __future__ import annotations

import re
from typing import Any, Callable


class _CommentStrippers:
    """Per-language helpers that strip comment markers into bare prose."""

    JSDOC_LINE  = re.compile(r"^\s*\*\s?", re.MULTILINE)
    JSDOC_OPEN  = re.compile(r"^\s*/\*\*?\s*")
    JSDOC_CLOSE = re.compile(r"\s*\*/\s*$")

    @classmethod
    def jsdoc(cls, text: str) -> str:
        text = cls.JSDOC_OPEN.sub("", text)
        text = cls.JSDOC_CLOSE.sub("", text)
        text = cls.JSDOC_LINE.sub("", text)
        return text.strip("\n").strip()

    @staticmethod
    def line_comments(text: str, marker: str) -> str:
        out: list[str] = []
        for line in text.splitlines():
            s = line.lstrip()
            if s.startswith(marker):
                s = s[len(marker):]
                if s.startswith(" "):
                    s = s[1:]
            out.append(s)
        return "\n".join(out).strip("\n").strip()


# Map language -> stripper(text) -> str.
DOC_STRIP: dict[str, Callable[[str], str]] = {
    "javascript": _CommentStrippers.jsdoc,
    "typescript": _CommentStrippers.jsdoc,
    "tsx":        _CommentStrippers.jsdoc,
    "java":       _CommentStrippers.jsdoc,
    "go":         lambda t: _CommentStrippers.line_comments(t, "//"),
    "rust":       lambda t: _CommentStrippers.line_comments(t, "///"),
    "ruby":       lambda t: _CommentStrippers.line_comments(t, "#"),
}


class DocstringExtractor:
    """Hide multi-language docstring conventions behind one interface."""

    DOC_STRIP = DOC_STRIP

    @classmethod
    def extract(cls, lang: str, node: Any, source: bytes) -> str:
        if lang == "python":
            return cls._python(node, source)
        raw = cls._preceding_comment(node, source)
        if not raw:
            return ""
        stripper = cls.DOC_STRIP.get(lang)
        return stripper(raw) if stripper else raw.strip()

    @staticmethod
    def _python(node: Any, source: bytes) -> str:
        body = node.child_by_field_name("body")
        if body is None:
            return ""
        for child in body.named_children:
            if child.type in ("expression_statement",) and child.named_children:
                inner = child.named_children[0]
                if inner.type in ("string", "string_literal"):
                    raw = source[inner.start_byte:inner.end_byte].decode("utf-8", "replace")
                    return raw.strip().strip("'\"").strip()
            break
        return ""

    @staticmethod
    def _preceding_comment(node: Any, source: bytes) -> str:
        """Walk siblings backwards collecting contiguous comment nodes."""
        sib = node.prev_named_sibling or node.prev_sibling
        chunks: list[str] = []
        last_start_line = node.start_point[0]
        while sib is not None and sib.type in ("comment", "line_comment", "block_comment"):
            if last_start_line - sib.end_point[0] > 1:
                break
            chunks.append(source[sib.start_byte:sib.end_byte].decode("utf-8", "replace"))
            last_start_line = sib.start_point[0]
            sib = sib.prev_named_sibling or sib.prev_sibling
        chunks.reverse()
        return "\n".join(chunks)
