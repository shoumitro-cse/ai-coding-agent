"""ast_layer/types.py — `Symbol`, `ParseResult`, `AstConfig` (plan §3.4, §3.7)."""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Any

# slots=True saves ~30% RAM at million-symbol scale; needs Python 3.10+.
_SLOTS: dict[str, bool] = {"slots": True} if sys.version_info >= (3, 10) else {}


@dataclass(**_SLOTS)
class Symbol:
    """Unified symbol record (plan §3.4).

    Every language adapter emits the same shape so downstream code
    (RAG enricher, patcher, planner) never branches on language.
    """

    kind:        str                                  # function | method | class | import | …
    name:        str                                  # short name: "find_user"
    fqn:         str                                  # fully-qualified: "pkg.users.UserRepo.find_user"
    lang:        str
    file:        str                                  # repo-relative
    start_line:  int                                  # 1-based, inclusive
    end_line:    int
    start_byte:  int = 0                              # for incremental edits / slicing
    end_byte:    int = 0
    args:        list[dict[str, Any]] = field(default_factory=list)
    returns:     str | None = None
    docstring:   str | None = None
    decorators:  list[str] = field(default_factory=list)
    parents:     list[str] = field(default_factory=list)
    is_async:    bool = False
    is_exported: bool = True
    is_test:     bool = False
    complexity:  int = 1                              # cyclomatic; 1 = trivial
    parser_ver:  str = ""


@dataclass
class ParseResult:
    """Output of a single :func:`parse_file` call (plan §3.7)."""

    file:    str
    lang:    str
    symbols: list[Symbol]
    errors:  list[tuple[int, int]] = field(default_factory=list)   # [(start_line, end_line)]
    parsed_at_ns: int = 0


@dataclass
class AstConfig:
    max_parse_bytes:   int = 2_000_000
    cache_max_entries: int = 2048
    package_roots:     tuple[str, ...] = ("src", "lib", "app")
