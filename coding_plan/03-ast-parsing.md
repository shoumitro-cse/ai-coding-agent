# 3. AST parsing → read code structure

> **Class contract** (see [README → OOP requirements](README.md#oop-requirements))
>
> | File | Class | Notes |
> |---|---|---|
> | `tools/ast_query.py` | `AstQueryTool(Tool)` | find defs/refs via tree-sitter |
> | `ast_layer/service.py` | `AstService` | facade for §2 / §4 / §19 |
> | `ast_layer/facade.py` | `Parser`, `ParseCache`, `Hasher` | bytes → `ParseResult` |
> | `ast_layer/adapters.py` | `LanguageAdapter`, `PythonAdapter`, `TreeSitterAdapter` | polymorphic per-language backend |
> | `ast_layer/python_adapter.py` | `PythonParser`, `PythonScopeBuilder`, `PythonCallGraphExtractor`, `CalleeResolver` | stdlib-`ast` paths |
> | `ast_layer/ts_adapter.py` | `TreeSitterParser`, `TreeSitterCallGraphExtractor`, `QueryLoader` | tree-sitter paths |
> | `ast_layer/treesitter.py` | `ParserPool`, `QueryPool`, `IncrementalEdit`, `ErrorGate`, `VersionStamp` | low-level primitives |
> | `ast_layer/index.py` | `SymbolIndex`, `SymbolIndexBuilder`, `TodoScanner`, `TestImplLinker`, `RepoWalker` | repo-wide build |
> | `ast_layer/detect.py` | `LangDetector`, `ModulePath` | extension/shebang → lang, path → fqn |
> | `ast_layer/docstrings.py` | `DocstringExtractor` | multi-language doc lookup |
> | `ast_layer/persist.py` | `IndexStore` | SQLite save / load |
> | `index/chunker.py` | `AstChunker` | shared with [01](01-code-indexing.md) |
> | `integrations/lsp/enrich.py` | `LspEnricher` | optionally feeds richer results into `AstQueryTool` (see [19](19-lsp.md)) |

AST (Abstract Syntax Tree) parsing turns source code into a tree your
agent can query. Unlike regex, an AST gives you exact **names, line
ranges, arguments, decorators, base classes, return types, docstrings,
and call sites** — the precise targets a [patcher](04-patch-editing.md)
needs and the precise anchors retrieval ([§2](02-rag-search.md)) and
SCIP ([§1.10](01-code-indexing.md)) attach metadata to.

This file describes the **single, language-agnostic AST layer** the
rest of the agent talks to. Internally it dispatches:

* **Python** → stdlib `ast` (free, exact)
* **Everything else** → **tree-sitter** (incremental, error-recovering,
  one parser per language, identical query language across all of them)
* **Cross-file resolution** → **SCIP** ([§1.10](01-code-indexing.md))
  for "go to definition" / "find references" with import resolution
* **Live editor sessions** → **LSP** ([§19](19-lsp.md)) when an
  editor is attached

> Related: [1. Code indexing](01-code-indexing.md), [2. RAG search](02-rag-search.md), [4. Patch editing](04-patch-editing.md), [9. Tool calling](09-tool-calling.md), [19. LSP integration](19-lsp.md), [20. Persistence](20-persistence.md)

```text
File path  +  source bytes  +  prev tree (if any)
  │
  ├──► language detect (extension, shebang, modeline) ─► python │ ts │ go │ ...
  │
  ├──► size guard (skip files > MAX_PARSE_BYTES, e.g. 2 MB)
  │
  ├──► error-tolerant parse  (with parser.timeout_micros guard)
  │       • Python: ast.parse  → on SyntaxError, fall through to TS
  │       • Others: tree_sitter.Parser.parse(prev_tree, bytes)   ← INCREMENTAL
  │
  ├──► tree-sitter query (.scm S-expression) ─► capture nodes
  │       (function, class, method, import, call, type, doc-comment)
  │
  ├──► doc-comment extractor  (Python docstring / JSDoc / godoc / Rust ///)
  │
  ├──► normalize → unified Symbol records (slots, immutable)
  │       {kind, name, fqn, lang, file, start, end, args, returns,
  │        docstring, decorators, parents, complexity, parser_ver}
  │
  ├──► scope + import resolver → fully-qualified names (FQN)
  │       • from .pkg import X as Y → Y resolves to <package>.pkg.X
  │       • monorepo roots from config (§23) handle src/, lib/, app/...
  │
  ├──► repo-wide indexes
  │       • symbols_by_name   (dict)
  │       • symbols_by_fqn    (dict)
  │       • calls             (caller_fqn → [callee_fqn])
  │       • hierarchy         (class_fqn → [base_fqn], reverse: subclasses)
  │       • imports           (file → [(module, alias, kind)])
  │       • file_to_symbols   (file → [Symbol])
  │       • line_to_symbol    (file, line → enclosing Symbol)
  │       • todos             (file, line, kind, text)
  │       • test_to_impl      (test_fqn → [target_fqn])
  │
  ├──► persist with (file_sha, lang, parser_version) ─► SQLite WAL
  │
  └──► incremental update on edit (tree-sitter edit + reparse)
         → patcher safety gate: refuse if reparse adds error nodes
```

## 3.1 Why an AST (and what it adds over regex / RAG)

| Question | Regex | RAG | AST |
|---|---|---|---|
| "def foo" inside a string/comment | false positive | maybe | **exact** |
| Multi-line decorators / type hints | breaks | maybe | **exact** |
| Nested classes & methods, scope | breaks | breaks | **exact** |
| Where is `X` *defined*? | guesses | similarity | **exact** + **all overloads** |
| Who *calls* `X`? | brittle | misses | **call graph** |
| What's the enclosing symbol of line 142? | impossible | impossible | **`line_to_symbol`** |
| What's the function's signature / return? | partial | partial | **typed** |
| Across languages, same answer? | no | yes | **yes (tree-sitter)** |

The AST layer feeds:

* The **chunker** ([§1.3](01-code-indexing.md)) — symbol-aware splits
* The **enricher** ([§1.5.1](01-code-indexing.md)) — `SYMBOL: foo (FunctionDef)`
* The **patcher** ([§4](04-patch-editing.md)) — exact `start/end_line`
* The **planner** ([§7](07-planning.md)) — "list all public endpoints"
* **`goto_definition` / `find_references`** tools ([§9](09-tool-calling.md))

## 3.2 Language detection

```python
from pathlib import Path

LANG_BY_EXT = {
    ".py": "python", ".pyi": "python",
    ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript", ".tsx": "tsx",
    ".go": "go", ".rs": "rust", ".java": "java", ".kt": "kotlin",
    ".rb": "ruby", ".php": "php", ".cs": "c_sharp", ".swift": "swift",
    ".c": "c", ".h": "c", ".cpp": "cpp", ".hpp": "cpp", ".cc": "cpp",
    ".sh": "bash", ".bash": "bash",
    ".sql": "sql", ".html": "html", ".css": "css", ".scss": "scss",
    ".md": "markdown", ".mdx": "markdown",
    ".json": "json", ".yaml": "yaml", ".yml": "yaml", ".toml": "toml",
    ".tf": "hcl",
}
EXTENSIONLESS = {"Dockerfile": "dockerfile", "Makefile": "make"}

class LangDetector:
    """Stateless language detector. Class form keeps the rule tables and
    the dispatch logic together so subclasses can override either piece
    (e.g. add modeline parsing) without monkey-patching a free function."""

    BY_EXT       = LANG_BY_EXT
    EXTENSIONLESS = EXTENSIONLESS

    @classmethod
    def detect(cls, path: Path, head_bytes: bytes = b"") -> str | None:
        if path.name in cls.EXTENSIONLESS:
            return cls.EXTENSIONLESS[path.name]
        if (lang := cls.BY_EXT.get(path.suffix.lower())):
            return lang
        if head_bytes.startswith(b"#!"):
            line = head_bytes.split(b"\n", 1)[0].decode("ascii", "ignore")
            if "python" in line: return "python"
            if "node"   in line: return "javascript"
            if "bash" in line or "/sh" in line: return "bash"
        return None
```

This is the same map as [§1.1](01-code-indexing.md) — keep one source
of truth in the codebase and import it both places.

## 3.3 Tree-sitter — one parser, every language

`py-tree-sitter` (Rust core, Python bindings) gives you:

1. **Error recovery** — a missing `}` doesn't kill the whole tree; you
   still get the surrounding symbols.
2. **Incremental parsing** — pass the previous tree + an `Edit`
   descriptor and it re-parses **only the changed sub-tree** in
   microseconds, not milliseconds.
3. **S-expression query language** — declarative pattern matching
   that's identical across all 100+ supported languages.
4. **CST not AST** — preserves comments, whitespace, and all tokens, so
   docstrings and decorators are reachable.

```python
# pip install tree_sitter_languages tree_sitter
import threading
from tree_sitter import Parser, Tree
from tree_sitter_languages import get_parser, get_language

MAX_PARSE_BYTES   = 2_000_000          # skip > 2 MB; tree-sitter loves them
PARSE_TIMEOUT_US  = 2_000_000          # 2 s hard cap; pathological inputs can hang

class ParserPool:
    """Process-wide pool of tree-sitter parsers.

    Parser construction is non-trivial AND a single Parser instance is not
    safe to share across threads, so each (language) gets a dedicated
    parser + lock. Stored as class attributes so every caller hits the same
    cache without passing the pool around.
    """

    _root_lock: threading.Lock = threading.Lock()
    _parsers:   dict[str, Parser]           = {}
    _locks:     dict[str, threading.Lock]   = {}

    @classmethod
    def get(cls, lang: str) -> tuple[Parser, threading.Lock]:
        with cls._root_lock:
            if lang not in cls._parsers:
                cls._parsers[lang] = get_parser(lang)
                cls._locks[lang]   = threading.Lock()
            return cls._parsers[lang], cls._locks[lang]

    @classmethod
    def parse(cls, lang: str, source: bytes,
              prev_tree: Tree | None = None) -> Tree | None:
        if len(source) > MAX_PARSE_BYTES:
            return None
        p, lock = cls.get(lang)
        with lock:                          # serialize: same Parser, many threads
            p.timeout_micros = PARSE_TIMEOUT_US
            try:
                return p.parse(source, prev_tree)
            finally:
                p.timeout_micros = 0        # reset for next caller
```

### 3.3.1 Incremental edits (the killer feature)

When the user types into a buffer, do **not** reparse the whole file.
Hand tree-sitter the byte offsets of the edit and the old tree:

```python
class IncrementalEdit:
    """Apply a single buffer edit to a tree-sitter Tree in-place.

    Wrapped as a class so the watcher (§1.11) can pass a long-lived
    `IncrementalEdit` instance configured for a particular buffer
    (e.g. line-vs-byte coordinate translation) instead of a tuple of args.
    """

    @staticmethod
    def apply(tree: Tree, *, start_byte: int, old_end_byte: int,
              new_end_byte: int, start_point, old_end_point, new_end_point) -> Tree:
        tree.edit(
            start_byte=start_byte, old_end_byte=old_end_byte, new_end_byte=new_end_byte,
            start_point=start_point, old_end_point=old_end_point, new_end_point=new_end_point,
        )
        return tree            # caller now reparses with this as prev_tree
```

A 10,000-line TypeScript file reparses in **<1 ms** after an
incremental edit vs ~50 ms cold. This is what makes a watcher-driven
agent ([§1.11](01-code-indexing.md)) feel instant.

### 3.3.2 Tree-sitter queries (S-expressions)

One `.scm` file per language captures the same kinds of nodes you'd
walk by hand — but declaratively, and the query engine is C-fast.

```scheme
; queries/python.scm  — captured by name @group
(function_definition
  name: (identifier) @function.name) @function.def

(class_definition
  name: (identifier) @class.name
  superclasses: (argument_list)? @class.bases) @class.def

(call
  function: [
    (identifier)            @call.name
    (attribute attribute: (identifier) @call.name)
  ]) @call.site

(import_statement      name: (dotted_name) @import.name)
(import_from_statement module_name: (dotted_name) @import.from)
```

```scheme
; queries/typescript.scm
(function_declaration name: (identifier) @function.name) @function.def
(method_definition    name: (property_identifier) @function.name) @function.def
(class_declaration    name: (type_identifier) @class.name) @class.def
(call_expression
  function: [(identifier) @call.name
             (member_expression property: (property_identifier) @call.name)]) @call.site
(import_statement source: (string) @import.from)
```

Run them:

```python
from tree_sitter import Query

class QueryPool:
    """Compiled query cache. Compilation is the expensive step — the
    captured matches are cheap. One pool per process; queries are
    keyed by (lang, scm_text) so two callers passing the same .scm
    string share the compiled object.
    """

    _lock:    threading.Lock        = threading.Lock()
    _queries: dict[tuple[str, str], Query] = {}

    @classmethod
    def get(cls, lang: str, scm_text: str) -> Query:
        key = (lang, scm_text)
        with cls._lock:
            q = cls._queries.get(key)
            if q is None:
                q = get_language(lang).query(scm_text)
                cls._queries[key] = q
            return q

    @classmethod
    def captures(cls, lang: str, scm_text: str, tree: Tree,
                 source: bytes) -> list[tuple[str, object, str]]:
        q = cls.get(lang, scm_text)
        out: list[tuple[str, object, str]] = []
        for node, name in q.captures(tree.root_node):
            text = source[node.start_byte:node.end_byte].decode("utf-8", "replace")
            out.append((name, node, text))
        return out
```

Add one `.scm` per language under `agent/queries/<lang>.scm`. The
**same** Python code reads them all — that's how Cursor / Cody / Aider
support 30+ languages without 30 hand-written walkers.

### 3.3.3 Parser version pinning

A tree-sitter grammar update can rename node kinds and silently break
your queries. Stamp every persisted symbol with the version stamp:

```python
import tree_sitter_languages, hashlib

class VersionStamp:
    """Stable hash of (package, grammar) for cache-busting on bumps."""

    @staticmethod
    def of(lang: str) -> str:
        pkg_ver = getattr(tree_sitter_languages, "__version__", "0")
        grammar = get_language(lang)
        return hashlib.blake2b(
            f"{lang}|{pkg_ver}|{grammar.version}".encode(),
            digest_size=8,
        ).hexdigest()
```

Bump invalidates the cache the same way `INDEX_VERSION` does in
[§1.5.5](01-code-indexing.md).

## 3.4 Unified `Symbol` record

All language adapters emit the **same shape** so downstream code never
branches on language.

```python
from dataclasses import dataclass, field, asdict
import sys

# slots=True → ~30% smaller per Symbol; matters at 1M-symbol scale.
# Requires Python 3.10+; fall back gracefully on older runtimes.
_SLOTS = {"slots": True} if sys.version_info >= (3, 10) else {}

@dataclass(**_SLOTS)
class Symbol:
    kind:        str               # function | method | class | enum | interface
                                   # | type_alias | const | import | module
    name:        str               # local short name: "find_user"
    fqn:         str               # fully-qualified: "pkg.users.UserRepo.find_user"
    lang:        str
    file:        str               # repo-relative
    start_line:  int               # 1-based, inclusive
    end_line:    int
    start_byte:  int               # for incremental edits + slicing
    end_byte:    int
    args:        list[dict]   = field(default_factory=list)   # [{name, type?, default?, kind?}]
    returns:     str | None   = None
    docstring:   str | None   = None
    decorators:  list[str]    = field(default_factory=list)
    parents:     list[str]    = field(default_factory=list)   # base classes / interfaces
    is_async:    bool         = False
    is_exported: bool         = True                          # public vs private
    is_test:     bool         = False                         # in tests/, name starts with test_
    complexity:  int          = 1                             # cyclomatic; 1 = trivial
    parser_ver:  str          = ""
```

`fqn` is the join key everywhere else (RAG, SCIP, patches, planner).
A name alone (`find_user`) is ambiguous in any non-trivial repo.

## 3.5 Python adapter — stdlib `ast`, exact

Python's stdlib AST is more precise for Python than tree-sitter (it
knows the language perfectly). Use it as the primary path for `.py`
and fall through to tree-sitter only on `SyntaxError`.

The adapter is split across three classes (plus a small `_AstUtils`
helper for the stateless `unparse` / `complexity` / `args` snippets):

* `PythonParser` — file → `list[Symbol]`
* `PythonScopeBuilder` — file → `{local_name: fqn}` (§3.6.3)
* `PythonCallGraphExtractor` — file → raw `(caller_fqn, callee, line)` edges (§3.8)

```python
import ast, sys


class _AstUtils:
    """Stateless ast helpers shared by the three Python classes."""

    @staticmethod
    def unparse(n) -> str:                          # 3.9+ has ast.unparse
        return ast.unparse(n) if hasattr(ast, "unparse") else ""

    @staticmethod
    def end(n) -> int:
        return getattr(n, "end_lineno", n.lineno)

    @staticmethod
    def docstring(n) -> str | None:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef,
                          ast.ClassDef, ast.Module)):
            return ast.get_docstring(n)
        return None

    @classmethod
    def args(cls, n: ast.AST) -> list[dict]:
        out, a = [], n.args
        defaults = [None] * (len(a.args) - len(a.defaults)) + \
                   [cls.unparse(d) for d in a.defaults]
        for arg, dflt in zip(a.args, defaults):
            out.append({"name": arg.arg,
                        "type": cls.unparse(arg.annotation) if arg.annotation else None,
                        "default": dflt, "kind": "positional"})
        if a.vararg:
            out.append({"name": a.vararg.arg, "kind": "vararg"})
        for arg in a.kwonlyargs:
            out.append({"name": arg.arg,
                        "type": cls.unparse(arg.annotation) if arg.annotation else None,
                        "kind": "keyword"})
        if a.kwarg:
            out.append({"name": a.kwarg.arg, "kind": "kwarg"})
        return out

    @staticmethod
    def complexity(n: ast.AST) -> int:
        """Cyclomatic complexity: 1 + count of decision points."""
        c = 1
        for sub in ast.walk(n):
            if isinstance(sub, (ast.If, ast.For, ast.AsyncFor, ast.While,
                                ast.ExceptHandler, ast.With, ast.AsyncWith,
                                ast.BoolOp, ast.IfExp, ast.Match)):
                c += 1
        return c


_TEST_DIRS = {"tests", "test", "__tests__", "spec", "specs"}


class PythonParser:
    """Stdlib-`ast` parser. Instantiate per file; call `.parse()` once.
    Returning `[]` on `SyntaxError` lets the facade fall through to
    tree-sitter, which has better recovery on broken sources.
    """

    def __init__(self, file: str, source: str, *, module_fqn: str = "") -> None:
        self.file       = file
        self.source     = source
        self.module_fqn = module_fqn

    def parse(self) -> list[Symbol]:
        try:
            tree = ast.parse(self.source)
        except SyntaxError:
            return []
        syms: list[Symbol] = []
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._emit_func(syms, node, parent_fqn="", kind="function")
            elif isinstance(node, ast.ClassDef):
                self._emit_class(syms, node)
            elif isinstance(node, ast.Import):
                self._emit_imports(syms, node)
            elif isinstance(node, ast.ImportFrom):
                self._emit_from_imports(syms, node)
        return syms

    # --- per-node emitters (split for clarity / override) ---

    def _emit_func(self, syms, node, *, parent_fqn: str, kind: str) -> None:
        name = node.name
        fqn  = (f"{parent_fqn}.{name}" if parent_fqn
                else f"{self.module_fqn}.{name}".lstrip("."))
        syms.append(Symbol(
            kind=kind, name=name, fqn=fqn, lang="python", file=self.file,
            start_line=node.lineno, end_line=_AstUtils.end(node),
            start_byte=0, end_byte=0,
            args=_AstUtils.args(node),
            returns=_AstUtils.unparse(node.returns) if node.returns else None,
            docstring=_AstUtils.docstring(node),
            decorators=[_AstUtils.unparse(d) for d in node.decorator_list],
            is_async=isinstance(node, ast.AsyncFunctionDef),
            is_exported=not name.startswith("_"),
            is_test=self._is_test(name),
            complexity=_AstUtils.complexity(node),
        ))

    def _emit_class(self, syms, node) -> None:
        cls_fqn = f"{self.module_fqn}.{node.name}".lstrip(".")
        syms.append(Symbol(
            kind="class", name=node.name, fqn=cls_fqn,
            lang="python", file=self.file,
            start_line=node.lineno, end_line=_AstUtils.end(node),
            start_byte=0, end_byte=0,
            parents=[_AstUtils.unparse(b) for b in node.bases],
            decorators=[_AstUtils.unparse(d) for d in node.decorator_list],
            docstring=_AstUtils.docstring(node),
            is_exported=not node.name.startswith("_"),
        ))
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._emit_func(syms, item, parent_fqn=cls_fqn, kind="method")

    def _emit_imports(self, syms, node: ast.Import) -> None:
        for alias in node.names:
            syms.append(Symbol(
                kind="import", name=alias.asname or alias.name,
                fqn=alias.name, lang="python", file=self.file,
                start_line=node.lineno, end_line=node.lineno,
                start_byte=0, end_byte=0,
            ))

    def _emit_from_imports(self, syms, node: ast.ImportFrom) -> None:
        mod = node.module or ""
        for alias in node.names:
            syms.append(Symbol(
                kind="import", name=alias.asname or alias.name,
                fqn=f"{mod}.{alias.name}".strip("."),
                lang="python", file=self.file,
                start_line=node.lineno, end_line=node.lineno,
                start_byte=0, end_byte=0,
            ))

    def _is_test(self, name: str) -> bool:
        if (name.startswith("test_") or name.endswith("_test")
                or name.endswith("Test")):
            return True
        parts = self.file.replace("\", "/").split("/")
        return any(p in _TEST_DIRS for p in parts)
```

## 3.6 Tree-sitter adapter — every other language

```python
class TreeSitterParser:
    """Generic tree-sitter → list[Symbol] adapter.

    The same instance can be reused across files of the same language;
    `.parse()` is stateless w.r.t. the source bytes.
    """

    def __init__(self, file: str, source: bytes, lang: str,
                 module_fqn: str = "") -> None:
        self.file       = file
        self.source     = source
        self.lang       = lang
        self.module_fqn = module_fqn

    def parse(self) -> ParseResult | None:
        tree = ParserPool.parse(self.lang, self.source)
        if tree is None:
            return None
        scm  = QueryLoader.load(self.lang)
        caps = QueryPool.captures(self.lang, scm, tree, self.source)
        syms = self._captures_to_symbols(caps)
        return ParseResult(
            file=self.file, lang=self.lang, symbols=syms, tree=tree,
            errors=ErrorGate.error_ranges(tree),
            parsed_at_ns=time.time_ns(),
        )

    # --- helpers ---

    def _captures_to_symbols(self, caps) -> list[Symbol]:
        pv = VersionStamp.of(self.lang)
        by_node: dict[int, dict] = {}
        for name, node, _ in caps:
            if name.endswith(".def") or name.endswith(".site"):
                by_node[node.id] = {"_node": node, "_role": name, "captures": {}}
        for name, node, text in caps:
            if name.endswith(".name") or name in (
                "class.bases", "import.from", "import.name",
            ):
                cur = node.parent
                while cur is not None and cur.id not in by_node:
                    cur = cur.parent
                if cur is not None:
                    by_node[cur.id]["captures"][name] = (node, text)

        syms: list[Symbol] = []
        for rec in by_node.values():
            node, role, cap = rec["_node"], rec["_role"], rec["captures"]
            if role == "function.def":
                short = cap.get("function.name", (None, "<anon>"))[1]
                syms.append(Symbol(
                    kind="function", name=short,
                    fqn=f"{self.module_fqn}.{short}".lstrip("."),
                    lang=self.lang, file=self.file,
                    start_line=node.start_point[0] + 1,
                    end_line=node.end_point[0] + 1,
                    start_byte=node.start_byte, end_byte=node.end_byte,
                    is_exported=not short.startswith("_"),
                    parser_ver=pv,
                ))
            elif role == "class.def":
                short = cap.get("class.name", (None, "<anon>"))[1]
                bases = cap.get("class.bases", (None, ""))[1]
                syms.append(Symbol(
                    kind="class", name=short,
                    fqn=f"{self.module_fqn}.{short}".lstrip("."),
                    lang=self.lang, file=self.file,
                    start_line=node.start_point[0] + 1,
                    end_line=node.end_point[0] + 1,
                    start_byte=node.start_byte, end_byte=node.end_byte,
                    parents=[bases] if bases else [],
                    is_exported=not short.startswith("_"),
                    parser_ver=pv,
                ))
            # call.site is recorded by TreeSitterCallGraphExtractor (§3.8)
        return syms


class QueryLoader:
    """Resolves `<lang>.scm` files shipped beside the package."""

    QUERY_DIR = Path(__file__).parent / "queries"

    @classmethod
    def load(cls, lang: str) -> str:
        return (cls.QUERY_DIR / f"{lang}.scm").read_text()
```

The `module_fqn` is computed from the path: `src/users/repo.py` →
`src.users.repo`. For TS/JS, drop the extension; for Go, use the
package declaration; for Java, use `package …;`.

### 3.6.1 Error-tolerant parsing

Tree-sitter never raises on syntax errors — it inserts `ERROR` nodes
and keeps going. Surface them, but **do not** discard the rest of the
tree. All four operations live on a single `ErrorGate` class so the
patcher (§4) reaches for one collaborator instead of three free funcs:

```python
class ErrorGate:
    """Tree-sitter error inspection + safe-edit gate."""

    @staticmethod
    def has_errors(tree: Tree | None) -> bool:
        return bool(tree and tree.root_node.has_error)   # cheap O(1)

    @staticmethod
    def error_ranges(tree: Tree | None) -> list[tuple[int, int]]:
        if tree is None:
            return []
        out, stack = [], [tree.root_node]
        while stack:
            n = stack.pop()
            if n.is_error or n.type == "ERROR":
                out.append((n.start_point[0] + 1, n.end_point[0] + 1))
            stack.extend(n.children)
        return out

    @classmethod
    def would_introduce_errors(cls, lang: str,
                               old_source: bytes, new_source: bytes) -> bool:
        """True if applying `new_source` produces NEW error ranges absent before."""
        old_tree = ParserPool.parse(lang, old_source)
        new_tree = ParserPool.parse(lang, new_source)
        if old_tree is None or new_tree is None:
            return False                          # too big / no parser — caller decides
        old_err = set(cls.error_ranges(old_tree))
        new_err = set(cls.error_ranges(new_tree)) - old_err
        return bool(new_err)
```

The patcher (§4) calls `ErrorGate.would_introduce_errors(...)` and
refuses any patch that *introduces* new error nodes — a
syntax-correctness gate that costs ~zero. For Python the patcher
should additionally try `ast.parse(new_source)` and reject on
`SyntaxError`; stdlib is stricter than tree-sitter.

## 3.6.2 Doc-comment extractor (one shape, every language)

Docstrings power "summarize this function" and search-by-intent.
Python gets them from `ast.get_docstring`; everything else needs
language-specific lookup of the *preceding* comment trivia in the CST.

A single `DocstringExtractor` owns both the trivia walk and the
per-language strip rules so callers never need to know which mode is
active:

```python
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
                s = s[len(marker):].lstrip(" ")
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
            if child.type == "expression_statement" and child.named_children:
                inner = child.named_children[0]
                if inner.type in ("string", "string_literal"):
                    raw = source[inner.start_byte:inner.end_byte].decode("utf-8", "replace")
                    return raw.strip().strip("'\"").strip()
            break
        return ""

    @staticmethod
    def _preceding_comment(node: Any, source: bytes) -> str:
        sib = node.prev_named_sibling or node.prev_sibling
        chunks: list[str] = []
        last_start = node.start_point[0]
        while sib is not None and sib.type in (
            "comment", "line_comment", "block_comment",
        ):
            if last_start - sib.end_point[0] > 1:
                break
            chunks.append(source[sib.start_byte:sib.end_byte].decode("utf-8", "replace"))
            last_start = sib.start_point[0]
            sib = sib.prev_named_sibling or sib.prev_sibling
        chunks.reverse()
        return "\n".join(chunks)
```

Wire into the tree-sitter adapter ([§3.6](#36-tree-sitter-adapter--every-other-language))
by calling `DocstringExtractor.extract(lang, node, source)` next to each
`function.def` and `class.def` capture.

## 3.6.3 Scope + import resolver → FQN

A call like `db.find(id)` is meaningless without knowing what `db` is.
The resolver consumes the imports table and produces a per-file
**name → FQN** map that the call-graph and SCIP fallback both use.

Handles the four import patterns that cover ~99% of real Python code
(equivalent rules apply for TS `import { X as Y } from '..'`, Go
`import alias "path"`, Rust `use crate::x::Y as Z;`):

```python
import ast


class PythonScopeBuilder:
    """Per-file `local_name -> fqn` map for Python module-level scope.

    Class form bundles the file/source/module-fqn so the four
    `_handle_*` branches can be subclassed/extended (e.g. recognise
    `TypeAlias = ...` rebinds) without rewriting the loop.
    """

    def __init__(self, file: str, source: str, *, module_fqn: str) -> None:
        self.file       = file
        self.source     = source
        self.module_fqn = module_fqn
        self.pkg_parts  = module_fqn.split(".")

    def build(self) -> dict[str, str]:
        try:
            tree = ast.parse(self.source)
        except SyntaxError:
            return {}
        scope: dict[str, str] = {}
        for node in tree.body:
            if isinstance(node, ast.Import):
                for a in node.names:                # import x, x.y as z
                    local = a.asname or a.name.split(".", 1)[0]
                    scope[local] = a.name
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if node.level:                      # relative: from . import x
                    base = self.pkg_parts[: max(0, len(self.pkg_parts) - node.level)]
                    mod  = ".".join([*base, mod] if mod else base)
                for a in node.names:
                    local = a.asname or a.name
                    scope[local] = (
                        f"{mod}.{a.name}".strip(".") if a.name != "*" else mod
                    )
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                scope[node.name] = f"{self.module_fqn}.{node.name}".lstrip(".")
            elif isinstance(node, ast.ClassDef):
                scope[node.name] = f"{self.module_fqn}.{node.name}".lstrip(".")
        return scope
```

For monorepos the `module_fqn` calculation needs **configurable
package roots** — `src/`, `lib/`, `app/`, `packages/<name>/src/`. Read
them from [§23. Configuration](23-config.md):

```python
from typing import Iterable


class ModulePath:
    """Path → dotted module FQN, with configurable monorepo roots."""

    DEFAULT_ROOTS: tuple[str, ...] = ("src", "lib", "app")

    @classmethod
    def to_module(cls, file: str,
                  package_roots: Iterable[str] = DEFAULT_ROOTS) -> str:
        parts = list(Path(file).with_suffix("").parts)
        # strip the longest matching prefix from package_roots (sorted long→short)
        for root in sorted(package_roots, key=lambda r: -len(r)):
            rp = root.split("/")
            if parts[: len(rp)] == rp:
                parts = parts[len(rp):]
                break
        if parts and parts[-1] == "__init__":
            parts = parts[:-1]
        return ".".join(parts)
```

## 3.7 Unified façade

Two small classes do the work; the rest of the agent imports `Parser`
(or, more often, the higher-level `AstService` that wraps it).

* `ParseCache` — bounded LRU keyed by `(file, sha, lang, parser_ver)`
* `Parser` — dispatches by detected language and fills a `ParseResult`

```python
import time
from collections import OrderedDict


@dataclass
class ParseResult:
    file: str
    lang: str
    symbols: list[Symbol]
    tree:    Tree | None              # tree-sitter tree, for incremental reparse
    errors:  list[tuple[int, int]]
    parsed_at_ns: int


class ParseCache:
    """Bounded LRU — unbounded dict OOMs on long-running daemons."""

    def __init__(self, max_entries: int = 4096) -> None:
        self._max  = max_entries
        self._lock = threading.Lock()
        self._map: "OrderedDict[tuple, ParseResult]" = OrderedDict()

    def get(self, key) -> ParseResult | None:
        with self._lock:
            res = self._map.get(key)
            if res is not None:
                self._map.move_to_end(key)
            return res

    def put(self, key, val: ParseResult) -> None:
        with self._lock:
            self._map[key] = val
            self._map.move_to_end(key)
            while len(self._map) > self._max:
                self._map.popitem(last=False)


class Hasher:
    """SHA helper kept on a class so callers can swap algorithm centrally."""

    @staticmethod
    def file_sha(data: bytes) -> str:
        import hashlib
        return hashlib.blake2b(data, digest_size=16).hexdigest()


class Parser:
    """`bytes → ParseResult` dispatcher. Holds an LRU cache so calling
    `.parse()` twice on the same (file, sha) is free.
    """

    def __init__(self, *, package_roots: tuple[str, ...] = ("src", "lib", "app"),
                 cache: ParseCache | None = None,
                 scm_loader=lambda lang: QueryLoader.load(lang)) -> None:
        self.package_roots = package_roots
        self.cache         = cache or ParseCache()
        self.scm_loader    = scm_loader

    def parse(self, file: str, source: bytes, *,
              file_sha: str = "",
              prev: Tree | None = None,
              package_roots: tuple[str, ...] | None = None) -> ParseResult:
        roots = package_roots or self.package_roots
        lang  = LangDetector.detect(Path(file), source[:128]) or "text"
        # parser_version included so a grammar bump silently invalidates
        pv  = VersionStamp.of(lang) if lang not in ("python", "text") else "py"
        sha = file_sha or Hasher.file_sha(source)
        key = (file, sha, lang, pv)
        if (cached := self.cache.get(key)) is not None:
            return cached

        text   = source.decode("utf-8", errors="replace")
        mod    = ModulePath.to_module(file, roots)
        syms:   list[Symbol] = []
        tree:   Tree | None  = None
        errors: list[tuple[int, int]] = []

        if lang == "python":
            syms = PythonParser(file, text, module_fqn=mod).parse()
            if not syms and text.strip():            # SyntaxError → tree-sitter fallback
                tree = ParserPool.parse("python", source, prev)
                if tree is not None:
                    res  = TreeSitterParser(file, source, "python", mod).parse()
                    syms = res.symbols if res else []
                    errors = ErrorGate.error_ranges(tree)
        elif lang != "text":
            res = TreeSitterParser(file, source, lang, mod).parse()
            if res is not None:
                tree, syms, errors = res.tree, res.symbols, res.errors

        out = ParseResult(file=file, lang=lang, symbols=syms, tree=tree,
                          errors=errors, parsed_at_ns=time.time_ns())
        self.cache.put(key, out)
        return out

    @staticmethod
    def would_introduce_errors(lang: str, old: bytes, new: bytes) -> bool:
        return ErrorGate.would_introduce_errors(lang, old, new)
```

> The `ModulePath` and `LangDetector` classes used here live in
> [§3.6.3](#363-scope--import-resolver--fqn) and [§3.2](#32-language-detection);
> `Parser.parse()` is the only method the rest of the agent needs.

## 3.8 Call graph

Resolved well enough to answer "who calls X?" for 95% of cases without
a full type-checker. For the last 5% — overrides, dynamic dispatch,
metaclasses — defer to **SCIP** ([§1.10](01-code-indexing.md)) which
runs a real compiler-grade indexer per language.

Two classes split the work cleanly:

* `PythonCallGraphExtractor` — per-file walk, emits short-name edges
* `CalleeResolver` — cross-file pass, rewrites short names to FQNs

```python
import ast


class PythonCallGraphExtractor:
    """Walks a Python file once and emits raw `(caller_fqn, callee_short, line)`
    tuples. Callee resolution is deferred to :class:`CalleeResolver` because
    it needs the cross-file imports table.
    """

    def __init__(self, file: str, source: str, *, module_fqn: str = "") -> None:
        self.file       = file
        self.source     = source
        self.module_fqn = module_fqn or ModulePath.to_module(file)

    def extract(self) -> list[tuple[str, str, int]]:
        try:
            tree = ast.parse(self.source)
        except SyntaxError:
            return []
        edges: list[tuple[str, str, int]] = []
        for node in tree.body:
            self._visit(node, self.module_fqn, edges)
        return edges

    def _visit(self, node, scope: str, edges: list) -> None:
        if isinstance(node, ast.ClassDef):
            new = f"{scope}.{node.name}".lstrip(".")
            for b in node.body:
                self._visit(b, new, edges)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            new = f"{scope}.{node.name}".lstrip(".")
            for b in node.body:
                self._visit(b, new, edges)
        else:
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    edges.append((scope, node.func.id, node.lineno))
                elif isinstance(node.func, ast.Attribute):
                    edges.append((scope, node.func.attr, node.lineno))
            for child in ast.iter_child_nodes(node):
                self._visit(child, scope, edges)


class CalleeResolver:
    """Cross-file resolution of short callee names → FQNs using the per-file
    imports table. Built once per index build with the set of defined FQNs.
    """

    def __init__(self, defined_fqns: set[str]) -> None:
        self.defined = defined_fqns

    def resolve(self, edges_by_file: dict[str, list[tuple[str, str, int]]],
                imports_by_file: dict[str, list[Symbol]]
                ) -> list[tuple[str, str, str, int]]:
        out: list[tuple[str, str, str, int]] = []
        for file, edges in edges_by_file.items():
            imports = {sym.name: sym.fqn for sym in imports_by_file.get(file, [])}
            for caller, callee, line in edges:
                target = imports.get(callee, callee)
                # if target is a defined FQN keep it; otherwise leave the
                # short name so SCIP / LSP can take a second pass
                out.append((caller, target if target in self.defined else callee,
                            file, line))
        return out
```

For non-Python languages, `TreeSitterCallGraphExtractor` consumes the
`call.site` captures from [§3.3.2](#332-tree-sitter-queries-s-expressions)
and emits the same `(caller, callee_short, line)` shape so
`CalleeResolver` works identically.

## 3.9 Repo-wide indexes

```python
from collections import defaultdict

class SymbolIndex:
    def __init__(self):
        self.by_fqn:    dict[str, Symbol]               = {}
        self.by_name:   dict[str, list[Symbol]]         = defaultdict(list)  # short → many
        self.by_file:   dict[str, list[Symbol]]         = defaultdict(list)
        self.calls:     list[tuple[str, str, str, int]] = []   # caller, callee, file, line
        self.imports:   dict[str, list[Symbol]]         = defaultdict(list)
        self.scopes:    dict[str, dict[str, str]]       = {}                 # file → {local: fqn}
        self.bases:     dict[str, list[str]]            = defaultdict(list)  # cls_fqn → [base_fqn]
        self.subclasses:dict[str, list[str]]            = defaultdict(list)  # base → [child]
        self.todos:     list[dict]                      = []                 # [{file, line, kind, text}]
        self.test_links:dict[str, list[str]]            = defaultdict(list)  # test_fqn → [target_fqn]
        self._lock = threading.RLock()

    def add(self, sym: Symbol):
        with self._lock:
            if sym.kind == "import":
                self.imports[sym.file].append(sym); return
            # collisions: prefer the one with a real def-site (skip duplicate stubs)
            prev = self.by_fqn.get(sym.fqn)
            if prev and prev.end_line - prev.start_line > sym.end_line - sym.start_line:
                return
            self.by_fqn[sym.fqn] = sym
            self.by_name[sym.name].append(sym)
            self.by_file[sym.file].append(sym)
            if sym.kind == "class":
                # resolve parent names against the file's scope (best-effort)
                scope = self.scopes.get(sym.file, {})
                for raw in sym.parents:
                    head = raw.split("[")[0].split("(")[0].strip()    # strip generics / call
                    base_fqn = scope.get(head.split(".")[0], head)
                    self.bases[sym.fqn].append(base_fqn)
                    self.subclasses[base_fqn].append(sym.fqn)

    def line_to_symbol(self, file: str, line: int) -> Symbol | None:
        """Smallest enclosing symbol — for 'what function am I in?'"""
        best = None
        for s in self.by_file.get(file, ()):
            if s.start_line <= line <= s.end_line:
                if best is None or (s.end_line - s.start_line) < (best.end_line - best.start_line):
                    best = s
        return best

    def goto_definition(self, name_or_fqn: str) -> list[Symbol]:
        if name_or_fqn in self.by_fqn:
            return [self.by_fqn[name_or_fqn]]
        return list(self.by_name.get(name_or_fqn, ()))

    def find_references(self, name_or_fqn: str) -> list[dict]:
        # callee may be FQN (resolved) or short name (unresolved)
        short = name_or_fqn.rsplit(".", 1)[-1]
        out = []
        for caller, callee, file, line in self.calls:
            if callee == name_or_fqn or callee == short:
                out.append({"caller": caller, "file": file, "line": line})
        return out

    def descendants_of(self, base_fqn: str) -> list[str]:
        """Transitive subclass closure — 'who implements Repository?'"""
        out, stack, seen = [], [base_fqn], {base_fqn}
        while stack:
            for child in self.subclasses.get(stack.pop(), ()):
                if child in seen: continue
                seen.add(child); out.append(child); stack.append(child)
        return out
```

`line_to_symbol` is what powers "you're in `UserRepo.find_by_id` —
want me to refactor it?" prompts. Cheap, exact, language-agnostic.
`descendants_of` powers "show me every implementation of `Repository`".

## 3.10 Build the index from a repo walk

Three classes do the work; each is independently testable and
replaceable:

* `TodoScanner` — file → list of `{file, line, kind, text}` markers
* `TestImplLinker` — fills `idx.test_links` from name heuristics
* `SymbolIndexBuilder` — orchestrates the two-pass parse + link
* `RepoWalker` — stdlib walk, skips junk dirs, filters by `LangDetector`

```python
import re
from concurrent.futures import ThreadPoolExecutor

TODO_RE = re.compile(r"\b(TODO|FIXME|HACK|XXX|BUG|NOTE)\b[:\(]?\s*(.+)")


class TodoScanner:
    """Extract TODO/FIXME/HACK/XXX/BUG/NOTE comments from a source file."""

    PATTERN = TODO_RE

    def __init__(self, file: str, source: str) -> None:
        self.file   = file
        self.source = source

    def scan(self) -> list[dict]:
        out: list[dict] = []
        for i, line in enumerate(self.source.splitlines(), 1):
            m = self.PATTERN.search(line)
            if m:
                out.append({"file": self.file, "line": i,
                            "kind": m.group(1), "text": m.group(2).strip()})
        return out


class TestImplLinker:
    """Heuristic test↔implementation linker (test_foo / fooTest / TestFoo → foo)."""

    def __init__(self, idx: "SymbolIndex") -> None:
        self.idx = idx

    def link(self) -> None:
        for fqn, sym in list(self.idx.by_fqn.items()):
            if not sym.is_test:
                continue
            for cand in self._candidates(sym.name):
                for hit in self.idx.by_name.get(cand, ()):
                    if not hit.is_test:
                        self.idx.test_links[fqn].append(hit.fqn)

    @staticmethod
    def _candidates(name: str) -> list[str]:
        out: list[str] = []
        if name.startswith("test_"): out.append(name[5:])
        if name.endswith("_test"):   out.append(name[:-5])
        if name.endswith("Test"):    out.append(name[:-4])
        if name.startswith("Test"):  out.append(name[4:])
        return out


class SymbolIndexBuilder:
    """Walk a repo and build a fully-linked :class:`SymbolIndex`.

    Two passes: collect per-file scopes (needed by base-class resolution
    in pass 2), then add symbols + call edges. Reuses `walk_repo` from
    §1.2 — do not duplicate file walking.
    """

    def __init__(self, repo_root: str | Path, *,
                 files: list[Path] | None = None,
                 cfg: AstConfig | None = None) -> None:
        self.cfg  = cfg or AstConfig()
        self.repo = Path(repo_root).resolve()
        self.files = files

    def build(self) -> SymbolIndex:
        files  = self.files if self.files is not None else RepoWalker(self.repo).walk()
        idx    = SymbolIndex()
        parser = Parser(package_roots=self.cfg.package_roots)

        def parse_one(p: Path):
            try:    data = p.read_bytes()
            except OSError: return None
            if len(data) > self.cfg.max_parse_bytes: return None
            rel  = str(p.relative_to(self.repo)) if p.is_relative_to(self.repo) else str(p)
            text = data.decode("utf-8", errors="replace")
            return parser.parse(rel, data), text, rel

        with ThreadPoolExecutor(max_workers=os.cpu_count() or 2) as pool:
            results = list(pool.map(parse_one, files))

        self._collect_scopes(idx, results)
        self._collect_symbols_and_edges(idx, results)
        TestImplLinker(idx).link()
        return idx

    def _collect_scopes(self, idx: SymbolIndex, results: list) -> None:
        for r in results:
            if r is None: continue
            res, text, rel = r
            if res.lang == "python":
                idx.scopes[rel] = PythonScopeBuilder(
                    rel, text,
                    module_fqn=ModulePath.to_module(rel, self.cfg.package_roots),
                ).build()
            # TS/Go/Rust scopes derive from `import` Symbols already in res.symbols

    def _collect_symbols_and_edges(self, idx: SymbolIndex, results: list) -> None:
        edges_by_file: dict[str, list[tuple[str, str, int]]] = {}
        for r in results:
            if r is None: continue
            res, text, rel = r
            for s in res.symbols:
                idx.add(s)
            idx.todos.extend(TodoScanner(rel, text).scan())
            adapter = get_adapter(res.lang)
            if adapter is None: continue
            edges_by_file[rel] = adapter.call_edges(
                rel, text.encode("utf-8", "replace"), res.symbols,
                module_fqn=ModulePath.to_module(rel, self.cfg.package_roots),
            )
        idx.calls = CalleeResolver(set(idx.by_fqn)).resolve(edges_by_file, idx.imports)


class RepoWalker:
    """Lightweight repo walk — only files :class:`LangDetector` recognises."""

    SKIP_DIRS = {
        ".git", ".hg", ".svn", "node_modules", "__pycache__",
        ".venv", "venv", ".tox", ".mypy_cache", ".pytest_cache",
        ".ruff_cache", "dist", "build", ".next", ".nuxt", "target",
    }

    def __init__(self, repo: Path) -> None:
        self.repo = repo

    def walk(self) -> list[Path]:
        out: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(self.repo):
            dirnames[:] = [d for d in dirnames if d not in self.SKIP_DIRS]
            for name in filenames:
                p = Path(dirpath) / name
                if LangDetector.detect(p) is not None:
                    out.append(p)
        return out
```

## 3.11 Incremental updates

When a single file changes (file watcher in
[§1.11](01-code-indexing.md)), `AstService.refresh_file` does the
minimal work — reparse, purge stale entries, re-add. There is no
separate `update_file` free function; the service owns the lifecycle:

```python
class AstService:
    # ...

    def refresh_file(self, file: str, source: bytes,
                     prev_tree: Tree | None = None) -> ParseResult:
        res = self.parser.parse(file, source, prev=prev_tree)   # incremental
        idx = self.index
        if idx is None:
            return res

        # purge old symbols / imports / calls for this file
        for s in idx.by_file.pop(file, ()):
            idx.by_fqn.pop(s.fqn, None)
            idx.by_name[s.name] = [x for x in idx.by_name[s.name] if x.file != file]
        idx.imports.pop(file, None)
        idx.calls = [c for c in idx.calls if c[2] != file]

        for s in res.symbols:
            idx.add(s)

        adapter = get_adapter(res.lang)
        if adapter is not None:
            edges = adapter.call_edges(
                file, source, res.symbols,
                module_fqn=ModulePath.to_module(file, self.cfg.package_roots),
            )
            idx.calls += CalleeResolver(set(idx.by_fqn)).resolve(
                {file: edges}, idx.imports,
            )
        return res
```

Combined with tree-sitter's incremental parse, a 50,000-line repo
re-indexes after a single keystroke in **<5 ms**.

## 3.12 Persisting the index

For multi-process agents (CLI + background worker + LSP client),
serialize to disk so cold-start doesn't reparse the whole repo. SQLite
gives you indexed lookups for free; everything lives behind
`IndexStore`:

```python
import sqlite3, json


class IndexStore:
    """SQLite-backed save/load for :class:`SymbolIndex`.

    Schema versioning piggybacks on `parser_ver` columns — a grammar
    bump invalidates rows naturally.
    """

    DEFAULT_PATH = ".agent/symbols.sqlite"

    def __init__(self, path: str = DEFAULT_PATH) -> None:
        self.path = path

    def save(self, idx: SymbolIndex) -> None:
        db = sqlite3.connect(self.path)
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript("""
          DROP TABLE IF EXISTS symbols; DROP TABLE IF EXISTS calls;
          CREATE TABLE symbols(fqn TEXT PRIMARY KEY, name TEXT, file TEXT,
                               kind TEXT, start_line INT, end_line INT,
                               lang TEXT, parser_ver TEXT, blob TEXT);
          CREATE INDEX symbols_name ON symbols(name);
          CREATE INDEX symbols_file ON symbols(file);
          CREATE TABLE calls(caller TEXT, callee TEXT, file TEXT, line INT);
          CREATE INDEX calls_callee ON calls(callee);
        """)
        db.executemany(
            "INSERT INTO symbols VALUES (?,?,?,?,?,?,?,?,?)",
            [(s.fqn, s.name, s.file, s.kind, s.start_line, s.end_line,
              s.lang, s.parser_ver, json.dumps(asdict(s)))
             for s in idx.by_fqn.values()],
        )
        db.executemany("INSERT INTO calls VALUES (?,?,?,?)", idx.calls)
        db.commit()

    def load(self) -> SymbolIndex:
        idx = SymbolIndex()
        db  = sqlite3.connect(self.path)
        for row in db.execute("SELECT blob FROM symbols"):
            idx.add(Symbol(**json.loads(row[0])))
        idx.calls = [tuple(r) for r in db.execute("SELECT * FROM calls")]
        return idx
```

A `name` lookup is now an indexed B-tree query — works at 1M-symbol
scale that an in-memory dict eventually loses.

## 3.13 Tools the agent gets for free

These plug straight into [§9. Tool calling](09-tool-calling.md):

| Tool | Implementation | Use case |
|---|---|---|
| `goto_definition(name)` | `idx.goto_definition` → SCIP fallback | "show me the def of `UserRepo`" |
| `find_references(name)` | `idx.find_references` → SCIP fallback | "what calls `validate_token`?" |
| `enclosing_symbol(file, line)` | `idx.line_to_symbol` | "what function am I in?" |
| `subclasses_of(class)` | `idx.descendants_of` | "who implements `Repository`?" |
| `superclasses_of(class)` | `idx.bases[fqn]` walked transitively | "what does `User` extend?" |
| `list_public_api(file)` | filter `is_exported and kind in {function, class}` | "summarize this file" |
| `list_endpoints()` | filter decorators (`@app.route`, `@router.get`) | "list all HTTP endpoints" |
| `tests_for(symbol)` | `idx.test_links` reverse lookup | "show tests for `find_by_id`" |
| `impl_of(test)` | `idx.test_links[fqn]` | "what does this test cover?" |
| `complexity_hotspots(n)` | top-N by `complexity` | "what should I refactor?" |
| `list_todos(kind=None)` | `idx.todos` filtered | "show me every TODO/FIXME" |
| `safe_to_apply(file, new_src)` | `not ErrorGate.would_introduce_errors(...)` (§3.6.1) | patcher syntax-correctness gate |
| `doc_for(symbol)` | `Symbol.docstring` | "what does this function do?" |

## 3.14 Example

```python
# sample.py
from typing import Optional

class ImageExtractor:
    @staticmethod
    def extract_pdf_images(file_path: str) -> list[bytes]:
        """Pull embedded images from a PDF."""
        return []

async def search_for_images(history: list[dict], user_query: str,
                            top_k: int = 5) -> Optional[list[dict]]:
    pass
```

```python
parser = Parser()
res = parser.parse("sample.py", Path("sample.py").read_bytes())
for s in res.symbols:
    print(s.kind, s.fqn, f"{s.start_line}-{s.end_line}",
          "args=", [a['name'] for a in s.args],
          "returns=", s.returns,
          "complexity=", s.complexity)
```

```text
import   typing.Optional      1-1
class    sample.ImageExtractor 3-7
method   sample.ImageExtractor.extract_pdf_images 4-7  args=['file_path'] returns='list[bytes]'   complexity=1
function sample.search_for_images 9-11  args=['history','user_query','top_k']  returns='Optional[list[dict]]'  complexity=1
```

## Pitfalls

```text
- Regex pretending to be an AST                  → "def foo" in a string fools you;
                                                   always parse
- ast.walk() vs tree.body                        → walk descends into methods,
                                                   double-counting; iterate tree.body
- end_lineno missing on Python <3.8              → fallback to lineno
- ast.unparse missing on Python <3.9             → guard with hasattr
- Dynamic code (eval/exec, getattr, monkeypatch) → AST cannot see it; document the gap
- Decorators that rewrite (@dataclass, @cache)   → AST shows source, not runtime;
                                                   keep both views available
- Non-Python files → "AST not supported"         → use tree-sitter; one query file per lang
- SyntaxError aborts the indexer                 → catch, log, fall through to tree-sitter
- Tree-sitter never raises on bad syntax         → check tree.root_node.has_error explicitly
- Pathological input hangs tree-sitter           → set parser.timeout_micros (§3.3) per call
- 50 MB minified file kills the parser           → MAX_PARSE_BYTES guard, return None early
- Re-parsing the whole file on every keystroke   → use tree-sitter Edit + incremental reparse
- Parser dict mutated from worker threads        → ParserPool serializes per-language
- Same Parser used concurrently across threads   → not safe; ParserPool holds a Lock per lang
- ParseCache dict grows forever in a daemon      → bounded LRU (cache_max_entries)
- Cache key (file, sha) misses parser version    → ParseCache key includes parser_version
- Building a Parser on every call                → ParserPool / QueryPool cache per language
- Python "ast" used for non-Python files         → dispatch by LangDetector.detect, not by
                                                   extension alone (shebangs exist)
- Returning short names ("find_user") only       → ambiguous in any real repo; emit FQNs
- "where is X defined?" returns wrong overload   → keep ALL hits, let the agent disambiguate
- Call graph misses imports / aliases            → PythonScopeBuilder resolves names per file;
                                                   CalleeResolver rewrites short → FQN
- Relative imports "from . import x" unresolved  → ImportFrom.level + module_fqn ancestry walk
- Monorepo treats everything as one package      → ModulePath uses configurable package_roots
                                                   (§23)
- Class hierarchy ignored                        → idx.bases / idx.subclasses; descendants_of
- Doc comments lost outside Python               → DocstringExtractor.extract on prev_sibling
- TODO/FIXME invisible to the agent              → TodoScanner + idx.todos
- Tests not linked to implementation             → TestImplLinker heuristic (test_X → X)
- is_test heuristic matches "latest" / "attest"  → split path on "/", check parts ∈ _TEST_DIRS
- Patcher applies syntactically-broken edit      → ErrorGate.would_introduce_errors gate
- Call graph misses dynamic dispatch / overrides → defer to SCIP (§1.10) for that 5%
- Tree-sitter grammar update silently shifts     → VersionStamp.of(lang) on every Symbol
- node kinds                                       and bust the cache on bump
- Re-indexing the whole repo on a 1-line edit    → AstService.refresh_file purges + adds
                                                   for one path
- In-memory dict at 1M symbols                   → persist to SQLite with indexed lookups;
                                                   slots=True on Symbol cuts ~30% RAM
- SymbolIndex mutated from worker threads        → RLock around .add() / index reads
- Reading the file twice (chunker + AST)         → pass bytes through; cache on (file, sha, ver)
- Walking the repo a second time                 → reuse walk_repo() from §1.2
- Decoding source twice (utf-8 + latin-1)        → use read_text() from §1.2, not raw decode
- Mixing test code into the symbol API           → flag is_test; filter at query time
- Treating a stub `def foo: ...` as the real def → keep the longer one in by_fqn collisions
- Comments / docstrings dropped                  → use tree-sitter CST (not AST) for non-Python;
                                                   ast.get_docstring for Python
- "list all endpoints" requires framework knobs  → match by decorator/attribute (@app.route,
                                                   @router.get, @RequestMapping, etc.)
- Cyclomatic complexity ignored                  → count branches in _complexity to surface
                                                   refactor candidates
- LSP and AST kept separate                      → AST = whole-repo offline,
                                                   LSP (§19) = live editor session;
                                                   same Symbol shape both sides
```

## Output shape (single `Symbol`)

```python
{
    "kind":        "method",
    "name":        "find_by_id",
    "fqn":         "users.repo.UserRepo.find_by_id",
    "lang":        "python",
    "file":        "src/users/repo.py",
    "start_line":  41,
    "end_line":    58,
    "start_byte":  1842,
    "end_byte":    2613,
    "args":        [
        {"name": "self",   "kind": "positional"},
        {"name": "user_id","type": "int", "kind": "positional"},
        {"name": "soft",   "type": "bool", "default": "False", "kind": "keyword"},
    ],
    "returns":     "Optional[User]",
    "docstring":   "Look up a user by primary key.",
    "decorators":  ["staticmethod"],
    "parents":     [],
    "is_async":    False,
    "is_exported": True,
    "is_test":     False,
    "complexity":  3,
    "parser_ver":  "a1b2c3d4e5f6g7h8",
}
```

This is the contract for [4. Patch editing](04-patch-editing.md)
(needs `file`, `start_line`, `end_line`), [2. RAG search](02-rag-search.md)
(needs `name`, `fqn`, `kind`), [9. Tool calling](09-tool-calling.md)
(`goto_definition`, `find_references`, `enclosing_symbol`), and
[19. LSP integration](19-lsp.md) (same shape, populated from
`textDocument/documentSymbol`).

## Coding steps (class-based reference implementation)

The AST layer ships as a small set of cooperating classes behind one
`AstService` facade. Each owns a single concern from §3.2–§3.12 and
can be swapped (e.g. add a new `LanguageAdapter` for an unsupported
grammar) without touching the others.

```text
AstService  ──orchestrates──┐
   │                        │
   ├── LangDetector         │  extension / shebang → language (§3.2)
   ├── ParserPool           │  thread-safe tree-sitter parsers (§3.3)
   ├── QueryPool            │  compiled per-language queries (§3.3.2)
   ├── ParseCache           │  bounded LRU keyed by (file, sha, lang, ver) (§3.7)
   ├── Parser               │  bytes → ParseResult, with size + timeout caps (§3.7)
   ├── LanguageAdapter      │  PythonAdapter / TreeSitterAdapter polymorphism
   │     ├── PythonParser           │  ast.parse → Symbol[] (§3.5)
   │     ├── PythonScopeBuilder     │  per-file FQN scope (§3.6.3)
   │     ├── PythonCallGraphExtractor │  call edges (§3.8)
   │     ├── TreeSitterParser       │  tree-sitter → Symbol[] (§3.6)
   │     └── TreeSitterCallGraphExtractor │ call edges from .scm
   ├── DocstringExtractor   │  multi-language docstrings (§3.6.2)
   ├── ModulePath           │  path → dotted module FQN (§3.6.3)
   ├── ErrorGate            │  has_errors / error_ranges / would_introduce_errors (§3.6.1)
   ├── TodoScanner          │  TODO / FIXME extractor (§3.10)
   ├── TestImplLinker       │  test ↔ implementation heuristics (§3.10)
   ├── RepoWalker           │  stdlib walk filtered by LangDetector (§3.10)
   ├── SymbolIndexBuilder   │  two-pass repo build (§3.10)
   ├── SymbolIndex          │  in-memory graph: by_fqn, scopes, bases… (§3.9)
   └── IndexStore           │  SQLite save / load (§3.12)
```

### Step 0 — config + dataclasses (already defined inline in §3.4)

```python
from dataclasses import dataclass

@dataclass
class AstConfig:
    max_parse_bytes:    int = 2_000_000
    parse_timeout_us:   int = 2_000_000
    cache_max_entries:  int = 4096
    package_roots:      tuple[str, ...] = ("src", "lib", "app")

# `Symbol` (slots=True) is defined in §3.4 and reused as-is.
```

### Step 1 — primitives that already exist

`ParserPool`, `QueryPool`, `IncrementalEdit`, `ErrorGate`,
`VersionStamp`, `LangDetector`, `ModulePath` are all defined in
§3.2–§3.6.3 and reused unchanged. Nothing wires them together
imperatively — they are class-method namespaces, ready to call.

### Step 2 — `ParseCache` + `Hasher` (see §3.7)

Both classes already shown in §3.7. `Parser` accepts an injected
`ParseCache` so a long-lived service can share one cache across
threads, and a one-shot CLI run can use the default.

### Step 3 — `Parser` (the bytes → ParseResult dispatcher, §3.7)

```python
parser = Parser(package_roots=("src",))
res    = parser.parse("src/users/repo.py", Path("src/users/repo.py").read_bytes())
# res.symbols, res.tree, res.errors, res.lang
```

### Step 4 — `LanguageAdapter` polymorphism

Adding a new language means subclassing `LanguageAdapter` and
registering it; nothing else changes:

```python
from abc import ABC, abstractmethod


class LanguageAdapter(ABC):
    """Polymorphic language backend used by Parser + SymbolIndexBuilder."""

    name: str

    @abstractmethod
    def parse(self, file: str, source: bytes, *, module_fqn: str
              ) -> tuple[list[Symbol], list[tuple[int, int]]]: ...

    @abstractmethod
    def call_edges(self, file: str, source: bytes, symbols: list[Symbol], *,
                   module_fqn: str) -> list[tuple[str, str, int]]: ...

    def would_introduce_errors(self, old: bytes, new: bytes) -> bool:
        return False


# Built-ins
class PythonAdapter(LanguageAdapter):
    name = "python"
    def parse(self, file, source, *, module_fqn):
        text = source.decode("utf-8", "replace")
        syms = PythonParser(file, text, module_fqn=module_fqn).parse()
        return syms, []
    def call_edges(self, file, source, symbols, *, module_fqn):
        text = source.decode("utf-8", "replace")
        return PythonCallGraphExtractor(file, text, module_fqn=module_fqn).extract()


class TreeSitterAdapter(LanguageAdapter):
    def __init__(self, lang: str): self.name = self.lang = lang
    def parse(self, file, source, *, module_fqn):
        if not is_available(): return [], []
        res = TreeSitterParser(file, source, self.lang, module_fqn).parse()
        return (res.symbols, res.errors) if res else ([], [])
    def call_edges(self, file, source, symbols, *, module_fqn):
        return TreeSitterCallGraphExtractor(
            file, source, self.lang, symbols, module_fqn=module_fqn,
        ).extract()
    def would_introduce_errors(self, old, new):
        return is_available() and ErrorGate.would_introduce_errors(self.lang, old, new)


# Registry
_ADAPTERS: dict[str, LanguageAdapter] = {"python": PythonAdapter()}

def register_adapter(adapter: LanguageAdapter) -> None:
    _ADAPTERS[adapter.name] = adapter

def get_adapter(lang: str) -> LanguageAdapter | None:
    if lang in _ADAPTERS:
        return _ADAPTERS[lang]
    if lang in TREESITTER_LANGS:
        _ADAPTERS[lang] = TreeSitterAdapter(lang)
        return _ADAPTERS[lang]
    return None
```

### Step 5 — `DocstringExtractor`, `ModulePath`, `PythonScopeBuilder`

Already class-based in §3.6.2 / §3.6.3. They are stateless (or
per-file) collaborators called by the adapters above; nothing to wire
in `AstService`.

### Step 6 — `ErrorGate` (already class, see §3.6.1)

The `Parser.would_introduce_errors(lang, old, new)` static method
delegates to `ErrorGate.would_introduce_errors`; the §4 patcher calls
`AstService.safe_to_apply(...)` which negates that.

### Step 7 — `TodoScanner` / `TestImplLinker` / `RepoWalker` / `SymbolIndexBuilder`

All four are defined in §3.10. `SymbolIndexBuilder` is the only one
the orchestrator touches; the rest are its private collaborators.

### Step 8 — `SymbolIndex` (already class, see §3.9)

Reused unchanged: `by_fqn` / `by_name` / `by_file` / `calls` /
`bases` / `subclasses` / `todos` / `test_links`,
plus `goto_definition` / `find_references` / `line_to_symbol` /
`descendants_of`.

### Step 9 — `AstService` (orchestrator / facade)

```python
class AstService:
    """Single entry point for §2 (symbol retriever), §4 (patcher gate),
    §19 (LSP). Compose once at startup; share across requests."""

    def __init__(self, repo_path: str = ".", *,
                 cfg: AstConfig | None = None,
                 parser: Parser | None = None,
                 store: IndexStore | None = None) -> None:
        self.cfg    = cfg or AstConfig()
        self.repo   = Path(repo_path).resolve()
        self.parser = parser or Parser(package_roots=self.cfg.package_roots,
                                       cache=ParseCache(self.cfg.cache_max_entries))
        self.store  = store or IndexStore()
        self.index: SymbolIndex | None = None

    # ---- one-time build over the repo ----
    def build_index(self, files: list[Path] | None = None) -> SymbolIndex:
        self.index = SymbolIndexBuilder(
            self.repo, files=files, cfg=self.cfg,
        ).build()
        return self.index

    # ---- per-file refresh (called by §1.9 reindex_changed) ----
    def refresh_file(self, file: str, source: bytes,
                     prev_tree: Tree | None = None) -> ParseResult:
        # full body shown in §3.11 — purges + re-adds for one path
        ...

    # ---- persistence ----
    def save(self) -> None: self.store.save(self.index)
    def load(self) -> SymbolIndex:
        self.index = self.store.load()
        return self.index

    # ---- thin convenience pass-throughs ----
    def goto_definition(self, fqn: str): return self.index.goto_definition(fqn)
    def find_references(self, fqn: str): return self.index.find_references(fqn)
    def line_to_symbol(self, file, line): return self.index.line_to_symbol(file, line)

    def safe_to_apply(self, lang: str, old: bytes, new: bytes) -> bool:
        adapter = get_adapter(lang)
        if adapter is None:
            return True
        return not adapter.would_introduce_errors(old, new)
```

### Step 10 — wire it up

```python
def main(repo: str) -> None:
    svc = AstService(repo_path=repo)
    idx = svc.build_index()
    print(f"indexed {len(idx.by_fqn)} symbols across {len(idx.by_file)} files")

    # §4 patcher gate
    print(svc.safe_to_apply(
        "python",
        b"def f():\n    return 1\n",
        b"def f():\n    retur 1\n",
    ))                                    # False

    svc.save()                            # → .agent/symbols.sqlite
```

### Class-responsibility cheatsheet

| Class                          | Owns                                        | Swap when                          |
|--------------------------------|---------------------------------------------|------------------------------------|
| `AstConfig`                    | Limits + package roots                      | Per-repo overrides                 |
| `LangDetector`                 | extension/shebang → language                | Add modeline / shebang heuristics  |
| `ParserPool` / `QueryPool`     | Tree-sitter parsers + compiled queries      | Switch grammar fork                |
| `IncrementalEdit`              | Apply Edit descriptor to a Tree             | Custom coordinate translation      |
| `ErrorGate`                    | has/error_ranges/would_introduce_errors     | Tighten / loosen tolerance         |
| `VersionStamp`                 | (lang, package, grammar) hash               | Custom version pinning             |
| `ParseCache`                   | (file, sha, lang, ver) → ParseResult LRU    | Move to disk (lmdb) for huge repos |
| `Hasher`                       | bytes → file_sha                            | Swap algorithm centrally           |
| `Parser`                       | bytes → `ParseResult` (size + timeout)      | Add streaming parse for >2 MB      |
| `LanguageAdapter` + subclasses | Polymorphic parse + call_edges per language | Add a new language                 |
| `PythonParser` / `PythonScopeBuilder` / `PythonCallGraphExtractor` / `CalleeResolver` | stdlib-`ast` paths       | Replace with libcst / RustPython   |
| `TreeSitterParser` / `TreeSitterCallGraphExtractor` / `QueryLoader` | tree-sitter paths        | Per-grammar tweaks                 |
| `DocstringExtractor`           | Per-language doc lookup                     | Add JSDoc / RustDoc nuances        |
| `ModulePath`                   | path → dotted module FQN                    | Generalize for JS namespaces       |
| `TodoScanner`                  | Source → TODO/FIXME records                 | Add custom marker syntax           |
| `TestImplLinker`               | Test ↔ impl name heuristics                 | Plug a smarter linker              |
| `RepoWalker`                   | Stdlib walk + skip-dir filter               | Switch to `git ls-files`           |
| `SymbolIndexBuilder`           | Two-pass repo build orchestration           | Stream incrementally               |
| `SymbolIndex`                  | In-memory cross-symbol graph                | Persist to sqlite for restart      |
| `IndexStore`                   | SQLite save / load                          | Move to DuckDB / Postgres          |
| `AstService`                   | Orchestration + facade for §2/§4/§19        | Wrap behind LSP / HTTP             |

`AstService` is what every other component imports. §2's
`SymbolRetriever` calls `svc.index.by_name`; §4's pre-flight gate
calls `svc.safe_to_apply()`; §19 wraps `svc.goto_definition()` over LSP.

### Class diagram

Composition / data-flow for one `AstService.build_index()` call,
plus the three public entry points other components use.

```text
                         ┌────────────────────┐
                         │     AstConfig      │  (limits, pkg roots)
                         └─────────┬──────────┘
                                   │
                                   ▼
                         ┌────────────────────┐
                         │     AstService     │  ── facade / orchestrator
                         └─┬──────┬─────────┬─┘
              ┌────────────┘      │         └─────────────┐
              │                   │                       │
              ▼                   ▼                       ▼
   ┌───────────────────┐  ┌──────────────┐       ┌───────────────┐
   │ SymbolIndexBuilder│  │   Parser     │       │  IndexStore   │
   │ (two-pass build)  │◇─┤ + ParseCache │       │ (SQLite WAL)  │
   └─────────┬─────────┘  └──────┬───────┘       └───────────────┘
             │ uses              │ uses
             ▼                   ▼
   ┌────────────────────────────────────────────┐
   │   LanguageAdapter (PythonAdapter |         │
   │                    TreeSitterAdapter)      │
   │      ─ parse(file, src) → Symbols          │
   │      ─ call_edges(...)  → edges            │
   │      ─ would_introduce_errors(old, new)    │
   └─────────┬─────────────┬─────────────┬──────┘
             │             │             │
             ▼             ▼             ▼
   ┌───────────────┐ ┌──────────────┐ ┌──────────────┐
   │ PythonParser  │ │TreeSitter    │ │  ErrorGate   │
   │ ScopeBuilder  │ │Parser        │ │ (errors,     │
   │ CallGraphExt  │ │CallGraphExt  │ │  patch gate) │
   │ CalleeResolver│ │QueryLoader   │ └──────────────┘
   └───────┬───────┘ └──────┬───────┘
           │ uses           │ uses
           ▼                ▼
     ┌──────────┐   ┌───────────────────────────────┐
     │ModulePath│   │ ParserPool / QueryPool /      │
     │LangDetect│   │ IncrementalEdit / VersionStamp│
     └──────────┘   └───────────────────────────────┘
                            ▲
                            │ feeds
   ┌─────────────────┐      │
   │ DocstringExtr.  │──────┘
   │ TodoScanner     │
   │ TestImplLinker  │
   │ RepoWalker      │
   └─────────────────┘
                                │
                                ▼
                      ┌────────────────────┐
                      │    SymbolIndex     │  by_fqn / by_name / by_file
                      │ (in-memory graph)  │  call-graph + reverse refs
                      └─────────┬──────────┘
                                │
                                ▼
         ┌──────────────────────────────────────────┐
         │  Public API exposed by AstService:       │
         │    .build_index()             → §1 / §22 │
         │    .index.by_name / .by_fqn   → §2 sym   │
         │    .safe_to_apply(lang,old,new)→ §4 gate │
         │    .goto_definition(fqn)      → §19 LSP  │
         │    .save() / .load()          → §20      │
         └──────────────────────────────────────────┘

  Legend:  ◇── owns / composes   ──▶ produces / feeds
```

No other component imports `Parser` / `LanguageAdapter` directly;
they reach in only through `AstService`, which keeps the parser pool,
cache, adapters, and gate behind one stable surface.

