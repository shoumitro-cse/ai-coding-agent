"""ast_layer/index.py — `SymbolIndex`, `build_symbol_index`, todos, test linkage (plan §3.9, §3.10).

AST — **Abstract Syntax Tree**.  This module parses Python source into
an AST, extracts symbols (classes, functions, methods, imports), and
builds a repo-wide cross-reference graph used by the RAG pipeline's
GraphExpander (stage 8) to pull definitions into context.

Runtime state diagram::

    SymbolIndexBuilder(repo_root)
      │
      └─ build()
           ├─ Pass 1: collect per-file scopes (import aliases → FQNs)
           │    └─ PythonScopeBuilder.build_scope(file)
           │
           └─ Pass 2: parse files → add symbols + call edges
                ├─ Parser.parse(file) → list[Symbol]
                │    └─ Symbol(fqn, name, kind, file, start_line, end_line, ...)
                │         fqn = **Fully Qualified Name** (e.g. "blog.models.Post.save")
                │         Uniquely identifies a symbol across the entire repo.
                │
                └─ SymbolIndex.add(sym)
                     ├─ by_fqn[sym.fqn] = sym          (exact FQN lookup)
                     ├─ by_name[sym.name].append(sym)   (short name lookup)
                     ├─ by_file[sym.file].append(sym)   (file → symbols)
                     ├─ bases / subclasses              (class hierarchy)
                     └─ calls[]                         (caller → callee edges)

    Read-side queries (used by GraphExpander):

    SymbolIndex
      ├─ goto_definition(name_or_fqn)  → list[Symbol]
      ├─ find_references(name_or_fqn)  → list[{caller, file, line}]
      ├─ line_to_symbol(file, line)    → Symbol | None
      ├─ descendants_of(base_fqn)      → list[str]  (transitive subclasses)
      └─ ancestors_of(fqn)             → list[str]  (transitive superclasses)

    TestImplLinker.link()  → populates test_links[test_fqn] → [impl_fqn]
"""
from __future__ import annotations

import os
import re
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .adapters import AdapterRegistry
from .detect import LangDetector, ModulePath
from .python_adapter import CalleeResolver, PythonScopeBuilder
from .types import AstConfig, Symbol


# ---------- todos (§3.10) ----------

TODO_RE = re.compile(r"\b(TODO|FIXME|HACK|XXX|BUG|NOTE)\b[:\(]?\s*(.+)")


class TodoScanner:
    """Extract TODO/FIXME/HACK/XXX/BUG/NOTE comments from a source file."""

    PATTERN = TODO_RE

    def __init__(self, file: str, source: str) -> None:
        self.file = file
        self.source = source

    def scan(self) -> list[dict]:
        out: list[dict] = []
        for i, line in enumerate(self.source.splitlines(), 1):
            m = self.PATTERN.search(line)
            if m:
                out.append({
                    "file": self.file,
                    "line": i,
                    "kind": m.group(1),
                    "text": m.group(2).strip(),
                })
        return out



# ---------- core index (§3.9) ----------

class SymbolIndex:
    """Repo-wide cross-symbol graph.

    Thread-safe under :attr:`_lock` (RLock — ``add()`` may indirectly
    re-enter on subclass linkage). ``goto_definition`` /
    ``find_references`` / ``line_to_symbol`` are the read-side hot paths.
    """

    def __init__(self) -> None:
        self.by_fqn:     dict[str, Symbol]                      = {}
        self.by_name:    dict[str, list[Symbol]]                = defaultdict(list)
        self.by_file:    dict[str, list[Symbol]]                = defaultdict(list)
        self.calls:      list[tuple[str, str, str, int]]        = []  # (caller, callee, file, line)
        self.imports:    dict[str, list[Symbol]]                = defaultdict(list)
        self.scopes:     dict[str, dict[str, str]]              = {}  # file → {local: fqn}
        self.bases:      dict[str, list[str]]                   = defaultdict(list)
        self.subclasses: dict[str, list[str]]                   = defaultdict(list)
        self.todos:      list[dict]                             = []
        self.test_links: dict[str, list[str]]                   = defaultdict(list)
        self._lock = threading.RLock()

    # ---------- mutation ----------

    def add(self, sym: Symbol) -> None:
        with self._lock:
            if sym.kind == "import":
                self.imports[sym.file].append(sym)
                return
            # Collisions: prefer the longer (real) definition over a stub.
            prev = self.by_fqn.get(sym.fqn)
            if prev is not None:
                prev_span = prev.end_line - prev.start_line
                new_span  = sym.end_line  - sym.start_line
                if prev_span >= new_span:
                    return
            self.by_fqn[sym.fqn] = sym
            self.by_name[sym.name].append(sym)
            self.by_file[sym.file].append(sym)
            if sym.kind == "class":
                scope = self.scopes.get(sym.file, {})
                for raw in sym.parents:
                    head = raw.split("[")[0].split("(")[0].strip()
                    if not head:
                        continue
                    base_fqn = scope.get(head.split(".")[0], head)
                    self.bases[sym.fqn].append(base_fqn)
                    self.subclasses[base_fqn].append(sym.fqn)

    def replace_file(self, file: str, syms: list[Symbol]) -> None:
        """Purge everything previously known about ``file`` and re-add (§3.11)."""
        with self._lock:
            for s in self.by_file.pop(file, []):
                self.by_fqn.pop(s.fqn, None)
                self.by_name[s.name] = [x for x in self.by_name[s.name] if x.file != file]
            self.imports.pop(file, None)
            self.calls = [c for c in self.calls if c[2] != file]
            for s in syms:
                self.add(s)

    # ---------- read-side queries ----------

    def line_to_symbol(self, file: str, line: int) -> Symbol | None:
        """Smallest enclosing symbol — answers "what function am I in?"."""
        best: Symbol | None = None
        with self._lock:
            for s in self.by_file.get(file, ()):
                if s.start_line <= line <= s.end_line:
                    if best is None or (s.end_line - s.start_line) < (best.end_line - best.start_line):
                        best = s
        return best

    def goto_definition(self, name_or_fqn: str) -> list[Symbol]:
        with self._lock:
            if name_or_fqn in self.by_fqn:
                return [self.by_fqn[name_or_fqn]]
            return list(self.by_name.get(name_or_fqn, ()))

    def find_references(self, name_or_fqn: str) -> list[dict]:
        short = name_or_fqn.rsplit(".", 1)[-1]
        out: list[dict] = []
        with self._lock:
            for caller, callee, file, line in self.calls:
                if callee == name_or_fqn or callee == short:
                    out.append({"caller": caller, "file": file, "line": line})
        return out

    def descendants_of(self, base_fqn: str) -> list[str]:
        """Transitive subclass closure."""
        out: list[str] = []
        with self._lock:
            stack, seen = [base_fqn], {base_fqn}
            while stack:
                for child in self.subclasses.get(stack.pop(), ()):
                    if child in seen:
                        continue
                    seen.add(child)
                    out.append(child)
                    stack.append(child)
        return out

    def ancestors_of(self, fqn: str) -> list[str]:
        """Transitive superclass closure."""
        out: list[str] = []
        with self._lock:
            stack, seen = [fqn], {fqn}
            while stack:
                for parent in self.bases.get(stack.pop(), ()):
                    if parent in seen:
                        continue
                    seen.add(parent)
                    out.append(parent)
                    stack.append(parent)
        return out


# ---------- test linkage (§3.10) ----------

class TestImplLinker:
    """Heuristic test↔implementation linker (test_foo / fooTest / TestFoo → foo)."""

    def __init__(self, idx: SymbolIndex) -> None:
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
        if name.startswith("test_"):
            out.append(name[5:])
        if name.endswith("_test"):
            out.append(name[:-5])
        if name.endswith("Test"):
            out.append(name[:-4])
        if name.startswith("Test"):
            out.append(name[4:])
        return out


# ---------- repo-wide build (§3.10) ----------

class SymbolIndexBuilder:
    """Walk a repo and build a fully-linked :class:`SymbolIndex`.

    Two passes: first collect per-file scopes (needed by base-class
    resolution in pass 2), then add symbols + call edges.
    """

    def __init__(
        self,
        repo_root: str | Path,
        *,
        files: list[Path] | None = None,
        cfg: AstConfig | None = None,
    ) -> None:
        self.cfg = cfg or AstConfig()
        self.repo = Path(repo_root).resolve()
        self.files = files

    def build(self) -> SymbolIndex:
        from .facade import Parser  # local import — avoid cycle

        files = self.files if self.files is not None else RepoWalker(self.repo).walk()
        idx = SymbolIndex()
        parser = Parser(package_roots=self.cfg.package_roots)

        def _parse_one(p: Path):
            try:
                data = p.read_bytes()
            except OSError:
                return None
            if len(data) > self.cfg.max_parse_bytes:
                return None
            try:
                rel = str(p.relative_to(self.repo))
            except ValueError:
                rel = str(p)
            text = data.decode("utf-8", errors="replace")
            res = parser.parse(rel, data, package_roots=self.cfg.package_roots)
            return res, text, rel

        workers = max(1, (os.cpu_count() or 2))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_parse_one, files))

        self._collect_scopes(idx, results)
        self._collect_symbols_and_edges(idx, results)
        TestImplLinker(idx).link()
        return idx

    def _collect_scopes(self, idx: SymbolIndex, results: list) -> None:
        for r in results:
            if r is None:
                continue
            res, text, rel = r
            if res.lang == "python":
                idx.scopes[rel] = PythonScopeBuilder(
                    rel, text,
                    module_fqn=ModulePath.to_module(rel, self.cfg.package_roots),
                ).build()

    def _collect_symbols_and_edges(self, idx: SymbolIndex, results: list) -> None:
        edges_by_file: dict[str, list[tuple[str, str, int]]] = {}
        for r in results:
            if r is None:
                continue
            res, text, rel = r
            for s in res.symbols:
                idx.add(s)
            idx.todos.extend(TodoScanner(rel, text).scan())
            adapter = AdapterRegistry.get(res.lang)
            if adapter is None:
                continue
            src_bytes = text.encode("utf-8", errors="replace")
            edges_by_file[rel] = adapter.call_edges(
                rel, src_bytes, res.symbols,
                module_fqn=ModulePath.to_module(rel, self.cfg.package_roots),
            )
        idx.calls = CalleeResolver(set(idx.by_fqn)).resolve(edges_by_file, idx.imports)


# ---------- repo walker (lightweight, stdlib-only) ----------

# Directories never worth parsing.
_SKIP_DIRS = {
    ".agent", ".git", ".hg", ".svn", "node_modules", "__pycache__",
    ".venv", "venv", ".tox", ".mypy_cache", ".pytest_cache",
    ".ruff_cache", "dist", "build", ".next", ".nuxt", "target",
}


class RepoWalker:
    """Lightweight repo walk — only files :class:`LangDetector` recognises."""

    SKIP_DIRS = _SKIP_DIRS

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
