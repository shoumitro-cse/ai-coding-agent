"""ast_layer/adapters.py — polymorphic `LanguageAdapter` interface.

Wraps the per-language parsers behind a single ABC so the facade and
call-graph builder can stay language-agnostic. Adding a new language now
means subclassing :class:`LanguageAdapter` and registering it via
:func:`register_adapter`.
"""
from __future__ import annotations

import ast
from abc import ABC, abstractmethod

from .python_adapter import PythonCallGraphExtractor, PythonParser
from .treesitter import ErrorGate, TreeSitterRuntime
from .ts_adapter import (
    SUPPORTED_LANGS as _TS_LANGS,
    TreeSitterCallGraphExtractor,
    TreeSitterParser,
)
from .types import Symbol


class LanguageAdapter(ABC):
    """Per-language strategy for parsing, call-edge extraction, and the
    syntax-safety gate. Subclasses are stateless; one instance per lang
    is registered at import time."""

    #: canonical language id (matches ``Symbol.lang`` / ``detect_lang``)
    lang: str = ""

    @abstractmethod
    def parse(
        self,
        file: str,
        source: bytes,
        *,
        module_fqn: str,
    ) -> tuple[list[Symbol], list[tuple[int, int]]]:
        """Return ``(symbols, error_ranges)``."""

    @abstractmethod
    def call_edges(
        self,
        file: str,
        source: bytes,
        symbols: list[Symbol],
        *,
        module_fqn: str,
    ) -> list[tuple[str, str, int]]:
        """Return raw ``(caller_fqn, callee_short_name, line)`` edges."""

    @abstractmethod
    def would_introduce_errors(self, old: bytes, new: bytes) -> bool:
        """``True`` iff ``new`` parses worse than ``old``."""


class PythonAdapter(LanguageAdapter):
    """stdlib-`ast` based adapter (plan §3.5/§3.8)."""

    lang = "python"

    def parse(
        self,
        file: str,
        source: bytes,
        *,
        module_fqn: str,
    ) -> tuple[list[Symbol], list[tuple[int, int]]]:
        text = source.decode("utf-8", errors="replace")
        syms = PythonParser(file, text, module_fqn=module_fqn).parse()
        errors: list[tuple[int, int]] = []
        if not syms and text.strip():
            try:
                ast.parse(text)
            except SyntaxError as e:
                line = getattr(e, "lineno", 1) or 1
                errors = [(line, line)]
        return syms, errors

    def call_edges(
        self,
        file: str,
        source: bytes,
        symbols: list[Symbol],
        *,
        module_fqn: str,
    ) -> list[tuple[str, str, int]]:
        text = source.decode("utf-8", errors="replace")
        return PythonCallGraphExtractor(file, text, module_fqn=module_fqn).extract()

    def would_introduce_errors(self, old: bytes, new: bytes) -> bool:
        old_ok = self._parses_ok(old.decode("utf-8", errors="replace"))
        new_ok = self._parses_ok(new.decode("utf-8", errors="replace"))
        return old_ok and not new_ok

    @staticmethod
    def _parses_ok(text: str) -> bool:
        try:
            ast.parse(text)
        except SyntaxError:
            return False
        return True


class TreeSitterAdapter(LanguageAdapter):
    """Generic tree-sitter adapter — one instance per supported lang."""

    def __init__(self, lang: str) -> None:
        self.lang = lang

    def parse(
        self,
        file: str,
        source: bytes,
        *,
        module_fqn: str,
    ) -> tuple[list[Symbol], list[tuple[int, int]]]:
        if not TreeSitterRuntime.is_available():
            return [], []
        res = TreeSitterParser(file, source, self.lang, module_fqn).parse()
        if res is None:
            return [], []
        return res.symbols, res.errors

    def call_edges(
        self,
        file: str,
        source: bytes,
        symbols: list[Symbol],
        *,
        module_fqn: str,
    ) -> list[tuple[str, str, int]]:
        return TreeSitterCallGraphExtractor(
            file, source, self.lang, symbols, module_fqn=module_fqn,
        ).extract()

    def would_introduce_errors(self, old: bytes, new: bytes) -> bool:
        if not TreeSitterRuntime.is_available():
            return False
        return ErrorGate.would_introduce_errors(self.lang, old, new)


# ---------- registry ----------

class AdapterRegistry:
    """Process-wide language → adapter registry (no module-level state)."""

    _adapters: dict[str, LanguageAdapter] = {}

    @classmethod
    def register(cls, adapter: LanguageAdapter) -> None:
        cls._adapters[adapter.lang] = adapter

    @classmethod
    def get(cls, lang: str) -> LanguageAdapter | None:
        """Return the adapter for ``lang`` or *None* if unsupported."""
        return cls._adapters.get(lang)


# Default registrations: stdlib Python wins for "python" (parity path);
# every other tree-sitter language gets a TreeSitterAdapter.
AdapterRegistry.register(PythonAdapter())
for _lang in _TS_LANGS:
    if _lang == "python":
        continue                               # PythonAdapter already wins
    AdapterRegistry.register(TreeSitterAdapter(_lang))


__all__ = [
    "LanguageAdapter",
    "PythonAdapter",
    "TreeSitterAdapter",
    "AdapterRegistry",
]
