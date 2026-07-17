"""ast_layer — language-agnostic AST surface (plan §3).

Stdlib-only core: full Python parsing via the standard ``ast`` module,
plus a multi-language ``Symbol`` shape so non-Python files can later be
filled in by a tree-sitter adapter without touching downstream code.
"""
from __future__ import annotations

from . import treesitter as treesitter
from .adapters import (
    AdapterRegistry,
    LanguageAdapter,
    PythonAdapter,
    TreeSitterAdapter,
)
from .detect import LANG_BY_EXT, EXTENSIONLESS, LangDetector, ModulePath
from .docstrings import DocstringExtractor
from .facade import Hasher, ParseCache, Parser
from .index import (
    RepoWalker,
    SymbolIndex,
    SymbolIndexBuilder,
    TestImplLinker,
    TodoScanner,
)
from .persist import IndexStore
from .python_adapter import (
    CalleeResolver,
    PythonCallGraphExtractor,
    PythonParser,
    PythonScopeBuilder,
)
from .service import AstService
from .ts_adapter import (
    SUPPORTED_LANGS as TREESITTER_LANGS,
    QueryLoader,
    TreeSitterCallGraphExtractor,
    TreeSitterParser,
)
from .treesitter import (
    ErrorGate,
    IncrementalEdit,
    ParserPool,
    QueryPool,
    TreeSitterRuntime,
    VersionStamp,
)
from .types import AstConfig, ParseResult, Symbol


__all__ = [
    # Core data shapes
    "AstConfig",
    "ParseResult",
    "Symbol",
    # Service / facade
    "AstService",
    "Parser",
    "ParseCache",
    "Hasher",
    # Adapters
    "LanguageAdapter",
    "PythonAdapter",
    "TreeSitterAdapter",
    "AdapterRegistry",
    # Detection
    "LangDetector",
    "ModulePath",
    "LANG_BY_EXT",
    "EXTENSIONLESS",
    # Index
    "SymbolIndex",
    "SymbolIndexBuilder",
    "TodoScanner",
    "TestImplLinker",
    "RepoWalker",
    # Persistence
    "IndexStore",
    # Python adapter internals
    "PythonParser",
    "PythonScopeBuilder",
    "PythonCallGraphExtractor",
    "CalleeResolver",
    # Tree-sitter adapter internals
    "TreeSitterParser",
    "TreeSitterCallGraphExtractor",
    "QueryLoader",
    "TREESITTER_LANGS",
    # Tree-sitter primitives
    "ParserPool",
    "QueryPool",
    "ErrorGate",
    "IncrementalEdit",
    "VersionStamp",
    "TreeSitterRuntime",
    "treesitter",
    # Docstrings
    "DocstringExtractor",
]
