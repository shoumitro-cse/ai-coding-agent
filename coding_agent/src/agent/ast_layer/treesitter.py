"""ast_layer/treesitter.py — `ParserPool`, `QueryPool`, `ErrorGate`,
`VersionStamp` (plan §3.3, §3.3.1, §3.3.3, §3.6.1).

This module is the only place that imports :mod:`tree_sitter`. Everything
else in :mod:`agent.ast_layer` reaches through the small surface defined
here and degrades cleanly when the optional dependency is absent.
"""
from __future__ import annotations

import hashlib
import threading
from typing import Any

# ---------- optional-import shim ----------

try:
    from tree_sitter_languages import get_language, get_parser  # type: ignore
    import tree_sitter_languages as _ts_langs                  # type: ignore
    _AVAILABLE = True
except Exception:  # noqa: BLE001 - any import failure → disabled
    get_language = None  # type: ignore[assignment]
    get_parser   = None  # type: ignore[assignment]
    _ts_langs    = None  # type: ignore[assignment]
    _AVAILABLE   = False


class TreeSitterRuntime:
    """Namespace for optional tree-sitter availability checks."""

    @staticmethod
    def is_available() -> bool:
        """Return *True* when the optional ``tree-sitter`` deps are importable."""
        return _AVAILABLE


# ---------- module defaults ----------

MAX_PARSE_BYTES:  int = 2_000_000        # skip > 2 MB; tree-sitter loves them
PARSE_TIMEOUT_US: int = 2_000_000        # 2 s hard cap per parse call


# ---------- parser pool (§3.3) ----------

class ParserPool:
    """Per-language parser cache with explicit serialisation locks.

    Tree-sitter parsers aren't safe across grammars on the same thread,
    so callers receive an explicit lock and serialise themselves
    instead of taking a global mutex.
    """

    _outer_lock = threading.Lock()
    _parsers: dict[str, Any] = {}
    _locks:   dict[str, threading.Lock] = {}

    @classmethod
    def get(cls, lang: str) -> tuple[Any, threading.Lock]:
        if not _AVAILABLE:
            raise RuntimeError("tree_sitter not installed; install extras [ast]")
        with cls._outer_lock:
            if lang not in cls._parsers:
                cls._parsers[lang] = get_parser(lang)            # type: ignore[misc]
                cls._locks[lang]   = threading.Lock()
            return cls._parsers[lang], cls._locks[lang]

    @classmethod
    def parse(
        cls, lang: str, source: bytes, prev_tree: Any | None = None,
    ) -> Any | None:
        """Parse ``source``; honours :data:`MAX_PARSE_BYTES` and timeout."""
        if not _AVAILABLE:
            return None
        if len(source) > MAX_PARSE_BYTES:
            return None
        parser, lock = cls.get(lang)
        with lock:
            had_timeout = False
            try:
                parser.timeout_micros = PARSE_TIMEOUT_US
                had_timeout = True
            except (AttributeError, TypeError):
                pass
            try:
                if prev_tree is None:
                    return parser.parse(source)
                return parser.parse(source, prev_tree)
            except Exception:                                # noqa: BLE001
                return None
            finally:
                if had_timeout:
                    try:
                        parser.timeout_micros = 0
                    except (AttributeError, TypeError):
                        pass


# ---------- incremental edits (§3.3.1) ----------

class IncrementalEdit:
    """Apply a single edit descriptor to a tree-sitter ``Tree``."""

    @staticmethod
    def apply(
        tree: Any,
        *,
        start_byte:    int,
        old_end_byte:  int,
        new_end_byte:  int,
        start_point:   tuple[int, int],
        old_end_point: tuple[int, int],
        new_end_point: tuple[int, int],
    ) -> Any:
        tree.edit(
            start_byte=start_byte, old_end_byte=old_end_byte, new_end_byte=new_end_byte,
            start_point=start_point, old_end_point=old_end_point, new_end_point=new_end_point,
        )
        return tree


# ---------- query pool (§3.3.2) ----------

class QueryPool:
    """Compile-and-cache pool for tree-sitter ``Query`` objects."""

    _lock = threading.Lock()
    _queries: dict[tuple[str, str], Any] = {}

    @classmethod
    def get(cls, lang: str, scm_text: str) -> Any:
        if not _AVAILABLE:
            raise RuntimeError("tree_sitter not installed; install extras [ast]")
        key = (lang, scm_text)
        with cls._lock:
            q = cls._queries.get(key)
            if q is None:
                q = get_language(lang).query(scm_text)        # type: ignore[misc]
                cls._queries[key] = q
            return q

    @classmethod
    def captures(
        cls, lang: str, scm_text: str, tree: Any, source: bytes,
    ) -> list[tuple[str, Any, str]]:
        q = cls.get(lang, scm_text)
        out: list[tuple[str, Any, str]] = []
        for node, name in q.captures(tree.root_node):
            text = source[node.start_byte:node.end_byte].decode("utf-8", "replace")
            out.append((name, node, text))
        return out


# ---------- error-tolerant parsing (§3.6.1) ----------

class ErrorGate:
    """Inspect tree-sitter trees for errors and compare across versions."""

    @staticmethod
    def has_errors(tree: Any | None) -> bool:
        return bool(tree is not None and tree.root_node.has_error)

    @staticmethod
    def error_ranges(tree: Any | None) -> list[tuple[int, int]]:
        if tree is None:
            return []
        out: list[tuple[int, int]] = []
        stack = [tree.root_node]
        while stack:
            n = stack.pop()
            is_err = (
                getattr(n, "is_error", False)
                or getattr(n, "is_missing", False)
                or n.type == "ERROR"
            )
            if is_err:
                out.append((n.start_point[0] + 1, n.end_point[0] + 1))
            if getattr(n, "has_error", False):
                stack.extend(n.children)
        return out

    @classmethod
    def would_introduce_errors(
        cls, lang: str, old_source: bytes, new_source: bytes,
    ) -> bool:
        if not _AVAILABLE:
            return False
        old_tree = ParserPool.parse(lang, old_source)
        new_tree = ParserPool.parse(lang, new_source)
        if old_tree is None or new_tree is None:
            return False
        old_dirty = cls.has_errors(old_tree)
        new_dirty = cls.has_errors(new_tree)
        if not new_dirty:
            return False
        if not old_dirty:
            return True
        old_err = set(cls.error_ranges(old_tree))
        new_err = set(cls.error_ranges(new_tree)) - old_err
        return bool(new_err)


# ---------- parser version stamping (§3.3.3) ----------

class VersionStamp:
    """Short, stable hash identifying a grammar build."""

    @staticmethod
    def of(lang: str) -> str:
        if not _AVAILABLE:
            return ""
        pkg_ver = getattr(_ts_langs, "__version__", "0")
        try:
            grammar_ver = get_language(lang).version             # type: ignore[misc]
        except Exception:                                         # noqa: BLE001
            grammar_ver = "0"
        return hashlib.blake2b(
            f"{lang}|{pkg_ver}|{grammar_ver}".encode(),
            digest_size=8,
        ).hexdigest()
