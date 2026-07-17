"""ast_layer/ts_adapter.py — `QueryLoader`, `TreeSitterParser`,
`TreeSitterCallGraphExtractor` (plan §3.6).
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from .docstrings import DocstringExtractor
from .types import ParseResult, Symbol
from .treesitter import ErrorGate, ParserPool, QueryPool, TreeSitterRuntime, VersionStamp


# Languages that have a .scm file shipped with the package.
SUPPORTED_LANGS: frozenset[str] = frozenset({
    "javascript", "typescript", "tsx", "go", "rust", "java", "python",
})


class QueryLoader:
    """Lazy, cached loader for the per-language ``*.scm`` query files."""

    _DIR = Path(__file__).parent / "queries"
    _CACHE: dict[str, str] = {}

    @classmethod
    def load(cls, lang: str) -> str | None:
        """Return query text for ``lang`` or *None* when missing."""
        if lang in cls._CACHE:
            return cls._CACHE[lang] or None
        path = cls._DIR / f"{lang}.scm"
        if not path.exists():
            cls._CACHE[lang] = ""
            return None
        text = path.read_text(encoding="utf-8")
        cls._CACHE[lang] = text
        return text


class _TestHeuristics:
    """Path/name heuristics for marking test files and exported symbols."""

    PATH_PARTS = ("tests", "test", "__tests__", "spec", "specs")

    @classmethod
    def is_test_file(cls, file: str) -> bool:
        p = file.replace("\\", "/").lower()
        parts = p.split("/")
        if any(seg in cls.PATH_PARTS for seg in parts):
            return True
        base = parts[-1]
        return (
            base.startswith("test_") or base.endswith("_test.go") or
            ".test." in base or ".spec." in base or
            base.endswith("test.java") or base.endswith("Tests.java")
        )

    @staticmethod
    def is_exported(lang: str, name: str) -> bool:
        if not name:
            return True
        if lang == "go":
            return name[0].isupper()
        if lang == "python":
            return not name.startswith("_")
        if lang in ("javascript", "typescript", "tsx"):
            return not name.startswith("_")
        return True


class _Complexity:
    """Rough, language-agnostic cyclomatic complexity over a TS node."""

    BRANCHING_TYPES: frozenset[str] = frozenset({
        "if_statement", "for_statement", "for_in_statement", "while_statement",
        "do_statement", "switch_statement", "case", "case_clause", "case_statement",
        "ternary_expression", "conditional_expression",
        "catch_clause", "try_statement",
        "match_expression", "match_arm",
        "&&", "||", "and", "or",
    })

    @classmethod
    def of(cls, node: Any) -> int:
        c = 1
        stack = [node]
        while stack:
            n = stack.pop()
            if n.type in cls.BRANCHING_TYPES:
                c += 1
            stack.extend(n.children)
        return c


class TreeSitterParser:
    """Parse one source file into a :class:`ParseResult` via tree-sitter."""

    def __init__(self, file: str, source: bytes, lang: str, module_fqn: str) -> None:
        self.file = file
        self.source = source
        self.lang = lang
        self.module_fqn = module_fqn

    def parse(self) -> ParseResult | None:
        if not TreeSitterRuntime.is_available():
            return None
        scm = QueryLoader.load(self.lang)
        if scm is None:
            return None
        tree = ParserPool.parse(self.lang, self.source)
        if tree is None:
            return None

        parser_ver = VersionStamp.of(self.lang)
        is_test_file = _TestHeuristics.is_test_file(self.file)

        defs: dict[int, dict[str, Any]] = {}
        name_caps: list[tuple[Any, str]] = []
        for cap_name, node, _text in QueryPool.captures(self.lang, scm, tree, self.source):
            role, _, kind = cap_name.partition(".")
            if kind == "def":
                defs.setdefault(node.start_byte, {
                    "kind":  role,
                    "node":  node,
                    "names": [],
                })
            elif kind == "name":
                name_caps.append((node, role))

        sorted_def_ranges = sorted(
            ((d["node"].start_byte, d["node"].end_byte, sb) for sb, d in defs.items()),
            key=lambda t: t[1] - t[0],
        )
        for nname, _role in name_caps:
            for sb, eb, def_sb in sorted_def_ranges:
                if sb <= nname.start_byte and nname.end_byte <= eb:
                    defs[def_sb]["names"].append(nname)
                    break

        symbols: list[Symbol] = []
        for entry in defs.values():
            sym = self._build_symbol(entry, is_test_file, parser_ver)
            if sym is not None:
                symbols.append(sym)

        return ParseResult(
            file=self.file,
            lang=self.lang,
            symbols=symbols,
            errors=ErrorGate.error_ranges(tree),
            parsed_at_ns=time.time_ns(),
        )

    def _build_symbol(self, entry: dict, is_test_file: bool, parser_ver: str) -> Symbol | None:
        node = entry["node"]
        kind = entry["kind"]
        names = entry["names"]
        if not names:
            return None
        nnode = names[0]
        name = self.source[nnode.start_byte:nnode.end_byte].decode("utf-8", "replace")
        if not name:
            return None

        sym_kind = self._refine_kind(kind, node)
        fqn = f"{self.module_fqn}.{name}" if self.module_fqn else name
        return Symbol(
            kind=sym_kind,
            name=name,
            fqn=fqn,
            lang=self.lang,
            file=self.file,
            start_line=node.start_point[0] + 1,
            end_line=node.end_point[0] + 1,
            start_byte=node.start_byte,
            end_byte=node.end_byte,
            docstring=DocstringExtractor.extract(self.lang, node, self.source) or None,
            is_async=any(c.type in ("async",) for c in node.children),
            is_exported=_TestHeuristics.is_exported(self.lang, name),
            is_test=is_test_file or name.lower().startswith("test"),
            complexity=_Complexity.of(node),
            parser_ver=parser_ver,
        )

    @staticmethod
    def _refine_kind(kind: str, node: Any) -> str:
        node_type = node.type
        if kind == "class":
            if node_type.startswith("interface"):
                return "interface"
            if node_type.startswith("struct"):
                return "struct"
            if node_type.startswith("trait"):
                return "trait"
            if node_type.startswith("enum"):
                return "enum"
            if node_type.startswith("type_alias") or node_type == "type_declaration":
                return "type"
            return "class"
        # Method vs function: heuristic — method if any ancestor is a class/impl.
        anc = node.parent
        while anc is not None:
            if anc.type in (
                "class_declaration", "class_definition", "interface_declaration",
                "impl_item", "object_declaration",
            ):
                return "method"
            anc = anc.parent
        return "function"


class TreeSitterCallGraphExtractor:
    """Emit ``(caller_fqn, callee_short_name, line)`` edges via ``@call.name``."""

    def __init__(
        self, file: str, source: bytes, lang: str, symbols: list[Symbol],
        *, module_fqn: str = "",
    ) -> None:
        self.file = file
        self.source = source
        self.lang = lang
        self.symbols = symbols
        self.module_fqn = module_fqn

    def extract(self) -> list[tuple[str, str, int]]:
        if not TreeSitterRuntime.is_available():
            return []
        scm = QueryLoader.load(self.lang)
        if scm is None:
            return []
        tree = ParserPool.parse(self.lang, self.source)
        if tree is None:
            return []

        ranges = sorted(
            ((s.start_byte, s.end_byte, s.fqn)
             for s in self.symbols if s.end_byte > s.start_byte),
            key=lambda t: t[1] - t[0],
        )

        edges: list[tuple[str, str, int]] = []
        for cap_name, node, text in QueryPool.captures(self.lang, scm, tree, self.source):
            if cap_name != "call.name":
                continue
            callee = text.strip()
            if not callee:
                continue
            line = node.start_point[0] + 1
            caller_fqn = self.module_fqn
            for sb, eb, fqn in ranges:
                if sb <= node.start_byte and node.end_byte <= eb:
                    caller_fqn = fqn
                    break
            edges.append((caller_fqn, callee, line))
        return edges
