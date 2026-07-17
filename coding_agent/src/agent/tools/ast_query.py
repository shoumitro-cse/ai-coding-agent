"""tools/ast_query.py — `AstQueryTool` (plan §3.13).

One LLM-facing tool, many verbs. Each verb maps to a method on the
shared :class:`AstService` (when available) or falls back to a
single-file stdlib ``ast`` walk. The agent chooses the verb via the
``op`` argument; ``query`` carries the verb-specific payload.

Verbs (all stdlib-only — no extra deps required):

* ``list``                — top-level defs/classes in one file
* ``def``                 — definitions of a name (file-scoped)
* ``ref``                 — references to a name (file-scoped)
* ``goto_definition``     — repo-wide def lookup by name or FQN
* ``find_references``     — repo-wide call sites of a name/FQN
* ``enclosing_symbol``    — smallest symbol containing (file, line)
* ``subclasses_of``       — transitive subclasses of a class FQN
* ``superclasses_of``     — transitive superclasses of a class FQN
* ``list_public_api``     — exported funcs/classes in one file
* ``list_endpoints``      — symbols decorated with route-style decorators
* ``tests_for``           — tests that target a given symbol FQN
* ``impl_of``             — implementation FQNs covered by a test
* ``complexity_hotspots`` — top-N symbols by cyclomatic complexity
* ``list_todos``          — all TODO/FIXME/HACK/XXX/BUG/NOTE markers
* ``safe_to_apply``       — would_introduce_errors gate (§3.6.1)
* ``doc_for``             — docstring of a symbol by FQN

Verbs that need a populated :class:`SymbolIndex` lazily build one the
first time they're called, then cache it on the tool instance. The
build is incremental on subsequent calls only when ``refresh=True``
is passed (cheap for the patcher's post-edit reindex).

Run-time state diagram (ASCII):

    Construction path — `AstQueryTool(repo_root=None, service=None)`:

            AstQueryTool(...)
                        |
                        v
            _root = Path(repo_root) if provided else None
            _service = injected AstService or None

    Tool entry path — `run(op, query, path, new_source, kind, refresh)`:

            verb = op.strip().lower()
                        |
                        v
            verb known?
                | no and query like "def:Name" or "list"
                |   -> parse legacy verb from query
                |
                +--> still unknown? return ToolResult(ok=False, error="unknown op")
                        |
                        v
            +------------------------------+
            | verb scope?                  |
            +------+-----------+-----------+
                         |           |
             file-scoped   gate-scoped       index-scoped
                         |           |                  |
                         v           v                  v
            _dispatch_file  _safe_to_apply    _dispatch_index
                         |           |                  |
                         +-----------+------------------+
                                                 |
                                                 v
                                 return ToolResult
            Any unexpected exception at tool boundary becomes
            ToolResult(ok=False, error="TypeError: ...")

    File-scoped path — `_dispatch_file(list|def|ref, path, name)`:

            resolve path
                |
                +--> missing/not file: error
                +--> suffix != .py: error
                |
                v
            read_text(errors="replace") + ast.parse(...)
                |
                +--> read/parse failure: error
                |
                v
            list -> _AstQueryHelpers.list_top_level(tree)
            def  -> _AstQueryHelpers.find_defs(tree, name)
            ref  -> _AstQueryHelpers.find_refs(tree, name)
                |
                v
            ToolResult(ok=True, data={"path": str(target), "hits": hits})

    Index-scoped path — `_dispatch_index(...)`:

            _ensure_index(refresh)
                |
                +--> _ensure_service():
                |      injected service? use it
                |      else repo_root? AstService(AstConfig(), repo_path=root)
                |      else return None
                |
                +--> if service.index is None or refresh: service.build_index()
                |
                v
            no index? -> error "no repo_root; cannot build SymbolIndex"
                |
                v
            verb dispatch:
                goto_definition     -> idx.goto_definition(query)
                find_references     -> idx.find_references(query)
                enclosing_symbol    -> parse "<file>:<line>" then idx.line_to_symbol
                subclasses_of       -> resolve class FQN then idx.descendants_of
                superclasses_of     -> resolve class FQN then idx.ancestors_of
                list_public_api     -> idx.by_file[path/query] exported funcs/classes
                list_endpoints      -> decorators matching route/get/post/... regex
                tests_for           -> reverse idx.test_links
                impl_of             -> idx.test_links[query]
                complexity_hotspots -> top-N functions/methods by complexity
                list_todos          -> idx.todos, optional kind filter
                doc_for             -> idx.by_fqn or first idx.by_name hit

    Safety gate path — `_safe_to_apply(path, new_source)`:

            resolve path -> file must exist
                        |
                        v
            lang = LangDetector.detect(target) or "text"
            old_bytes = target.read_bytes()
            new_bytes = new_source.encode("utf-8")
                        |
                        v
            svc = _ensure_service()
                | none -> error "no repo_root; cannot run safety gate"
                v
            svc.safe_to_apply(lang, old_bytes, new_bytes)
                        |
                        v
            ToolResult(ok=True, data={"safe": bool, "lang": lang})

Optional / default-constructed collaborators:

    AstQueryTool constructor
        repo_root    Path|None = None      used to resolve relative paths and lazily build AstService/SymbolIndex
        service      AstService|None       injected service wins; otherwise built on demand with AstConfig()

    Built / cached internally
        _root        Path|None
        _service     AstService|None       cached after first _ensure_service()
        SymbolIndex  built lazily by AstService.build_index(); rebuilt only when refresh=True

    Verb groups
        _FILE_SCOPED   {list, def, ref}            no SymbolIndex required
        _INDEX_SCOPED  repo-wide structure/query verbs; need SymbolIndex
        _GATE_SCOPED   {safe_to_apply}             parse-safety check

    Helpers
        _ROUTE_DECORATORS    route-style decorator regex for list_endpoints
        _AstQueryHelpers     stdlib AST scans, Symbol-to-dict conversion, short class name -> FQN promotion

Tool result contract:
        success -> ToolResult(ok=True, data={...})
        expected user/input failure -> ToolResult(ok=False, error="...")
        unexpected exception -> caught at run() boundary and returned as error

See [plan §3](../../../plan/03-ast-parsing.md).
"""
from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

from agent.ast_layer import (
    AstConfig,
    AstService,
    LangDetector,
    SymbolIndex,
)
from agent.tools.base import Tool, ToolResult


_ROUTE_DECORATORS = re.compile(
    r"\b(route|get|post|put|patch|delete|head|options|"
    r"RequestMapping|GetMapping|PostMapping|PutMapping|DeleteMapping|"
    r"PatchMapping|api|router|endpoint)\b",
    re.IGNORECASE,
)

_FILE_SCOPED  = {"list", "def", "ref"}
_INDEX_SCOPED = {
    "goto_definition", "find_references", "enclosing_symbol",
    "subclasses_of", "superclasses_of", "list_public_api",
    "list_endpoints", "tests_for", "impl_of",
    "complexity_hotspots", "list_todos", "doc_for",
}
_GATE_SCOPED  = {"safe_to_apply"}
_ALL_VERBS    = _FILE_SCOPED | _INDEX_SCOPED | _GATE_SCOPED


class AstQueryTool(Tool):
    """LLM-facing dispatcher over :mod:`agent.ast_layer`.

    Parameters
    ----------
    repo_root:
        Repository root used to resolve relative paths and seed
        :class:`AstService` for index-scoped verbs.
    service:
        Optional pre-built :class:`AstService`. When *None*, the tool
        constructs one on demand and reuses it across calls.
    """

    name = "ast_query"
    schema = {
        "type": "object",
        "description": (
            "Query the repo's AST for definitions, references, structure, "
            "endpoints, todos, complexity, etc. "
            "Pick `op` from: list, def, ref, goto_definition, find_references, "
            "enclosing_symbol, subclasses_of, superclasses_of, list_public_api, "
            "list_endpoints, tests_for, impl_of, complexity_hotspots, "
            "list_todos, safe_to_apply, doc_for."
        ),
        "properties": {
            "op": {
                "type": "string",
                "description": "Verb to dispatch (see description).",
            },
            "query": {
                "type": "string",
                "description": (
                    "Verb payload: a name/FQN, '<file>:<line>' for "
                    "enclosing_symbol, or an integer string for "
                    "complexity_hotspots. Empty for verbs that take none."
                ),
            },
            "path": {
                "type": "string",
                "description": "Repo-relative file (file-scoped verbs and safe_to_apply).",
            },
            "new_source": {
                "type": "string",
                "description": "Proposed new file content (safe_to_apply only).",
            },
            "kind": {
                "type": "string",
                "description": "Optional kind filter for list_todos (TODO|FIXME|...).",
            },
            "refresh": {
                "type": "boolean",
                "description": "Force a rebuild of the SymbolIndex before answering.",
            },
        },
        "required": [],
    }

    def __init__(
        self,
        repo_root: Path | None = None,
        *,
        service: AstService | None = None,
    ) -> None:
        self._root = Path(repo_root) if repo_root else None
        self._service = service

    # ---------- entry point ----------

    def run(
        self,
        op: str = "",
        query: str = "",
        path: str = "",
        new_source: str = "",
        kind: str = "",
        refresh: bool = False,
    ) -> ToolResult:
        verb = (op or "").strip().lower()
        if verb not in _ALL_VERBS:
            # Back-compat: legacy callers pass the verb in ``query`` —
            # either as ``"def:NAME"`` or as a bare ``"list"`` / ``"def"``.
            if not verb and query:
                head, sep, tail = query.partition(":")
                cand = head.strip().lower()
                if cand in _ALL_VERBS:
                    verb = cand
                    query = tail.strip() if sep else ""
        if verb not in _ALL_VERBS:
            return ToolResult(
                ok=False,
                error=f"unknown op '{op or query}': must be one of {sorted(_ALL_VERBS)}",
            )

        try:
            if verb in _FILE_SCOPED:
                return self._dispatch_file(verb, path, query)
            if verb in _GATE_SCOPED:
                return self._safe_to_apply(path, new_source)
            return self._dispatch_index(verb, query=query, path=path,
                                        kind=kind, refresh=refresh)
        except Exception as exc:  # noqa: BLE001 - tool boundary
            return ToolResult(
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
            )

    # ---------- file-scoped verbs (no SymbolIndex needed) ----------

    def _dispatch_file(self, verb: str, path: str, name: str) -> ToolResult:
        target = self._resolve(path)
        if target is None or not target.is_file():
            return ToolResult(ok=False, error=f"file not found: {path}")
        if target.suffix != ".py":
            return ToolResult(
                ok=False,
                error=f"file-scoped verbs are .py only (got {target.suffix})",
            )
        try:
            source = target.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(source, filename=str(target))
        except (OSError, SyntaxError) as exc:
            return ToolResult(ok=False, error=f"parse failed: {type(exc).__name__}: {exc}")

        if verb == "list":
            hits = _AstQueryHelpers.list_top_level(tree)
        elif verb == "def" and name:
            hits = _AstQueryHelpers.find_defs(tree, name)
        elif verb == "ref" and name:
            hits = _AstQueryHelpers.find_refs(tree, name)
        else:
            return ToolResult(
                ok=False,
                error=f"verb '{verb}' needs a non-empty `query` name",
            )
        return ToolResult(ok=True, data={"path": str(target), "hits": hits})

    # ---------- index-scoped verbs ----------

    def _dispatch_index(
        self,
        verb: str,
        *,
        query: str,
        path: str,
        kind: str,
        refresh: bool,
    ) -> ToolResult:
        idx = self._ensure_index(refresh=refresh)
        if idx is None:
            return ToolResult(ok=False, error="no repo_root; cannot build SymbolIndex")

        if verb == "goto_definition":
            return ToolResult(
                ok=True,
                data={"hits": [_AstQueryHelpers.sym_to_dict(s) for s in idx.goto_definition(query)]},
            )

        if verb == "find_references":
            return ToolResult(ok=True, data={"hits": idx.find_references(query)})

        if verb == "enclosing_symbol":
            file, _, line = query.partition(":")
            try:
                ln = int(line)
            except ValueError:
                return ToolResult(
                    ok=False,
                    error="enclosing_symbol expects 'query=\"<file>:<line>\"'",
                )
            sym = idx.line_to_symbol(file.strip(), ln)
            return ToolResult(ok=True, data={"symbol": _AstQueryHelpers.sym_to_dict(sym) if sym else None})

        if verb == "subclasses_of":
            return ToolResult(
                ok=True,
                data={"fqns": idx.descendants_of(_AstQueryHelpers.resolve_class_fqn(idx, query))},
            )

        if verb == "superclasses_of":
            return ToolResult(
                ok=True,
                data={"fqns": idx.ancestors_of(_AstQueryHelpers.resolve_class_fqn(idx, query))},
            )

        if verb == "list_public_api":
            target = path or query
            hits = [
                _AstQueryHelpers.sym_to_dict(s)
                for s in idx.by_file.get(target, ())
                if s.is_exported and s.kind in {"function", "method", "class"}
            ]
            return ToolResult(ok=True, data={"path": target, "hits": hits})

        if verb == "list_endpoints":
            hits: list[dict] = []
            for sym in idx.by_fqn.values():
                if any(_ROUTE_DECORATORS.search(d) for d in sym.decorators):
                    hits.append(_AstQueryHelpers.sym_to_dict(sym))
            return ToolResult(ok=True, data={"hits": hits})

        if verb == "tests_for":
            # Reverse the test_links map: who covers `query`?
            covers: list[str] = []
            for test_fqn, targets in idx.test_links.items():
                if query in targets:
                    covers.append(test_fqn)
            return ToolResult(ok=True, data={"tests": covers})

        if verb == "impl_of":
            return ToolResult(
                ok=True,
                data={"impls": list(idx.test_links.get(query, []))},
            )

        if verb == "complexity_hotspots":
            try:
                limit = int(query) if query else 10
            except ValueError:
                limit = 10
            ranked = sorted(
                (
                    s for s in idx.by_fqn.values()
                    if s.kind in {"function", "method"}
                ),
                key=lambda s: s.complexity,
                reverse=True,
            )[: max(1, limit)]
            return ToolResult(ok=True, data={"hits": [_AstQueryHelpers.sym_to_dict(s) for s in ranked]})

        if verb == "list_todos":
            todos = idx.todos
            if kind:
                k = kind.upper()
                todos = [t for t in todos if t.get("kind", "").upper() == k]
            return ToolResult(ok=True, data={"todos": todos})

        if verb == "doc_for":
            sym = idx.by_fqn.get(query)
            if sym is None:
                hits = idx.by_name.get(query, [])
                sym = hits[0] if hits else None
            if sym is None:
                return ToolResult(ok=False, error=f"symbol not found: {query}")
            return ToolResult(
                ok=True,
                data={"fqn": sym.fqn, "docstring": sym.docstring or ""},
            )

        return ToolResult(ok=False, error=f"verb not implemented: {verb}")

    # ---------- safety gate ----------

    def _safe_to_apply(self, path: str, new_source: str) -> ToolResult:
        target = self._resolve(path)
        if target is None or not target.is_file():
            return ToolResult(ok=False, error=f"file not found: {path}")
        lang = LangDetector.detect(target) or "text"
        try:
            old_bytes = target.read_bytes()
        except OSError as exc:
            return ToolResult(ok=False, error=f"read failed: {exc}")
        new_bytes = (new_source or "").encode("utf-8")
        svc = self._ensure_service()
        if svc is None:
            return ToolResult(ok=False, error="no repo_root; cannot run safety gate")
        ok = svc.safe_to_apply(lang, old_bytes, new_bytes)
        return ToolResult(ok=True, data={"safe": bool(ok), "lang": lang})

    # ---------- helpers ----------

    def _ensure_service(self) -> AstService | None:
        if self._service is not None:
            return self._service
        if self._root is None:
            return None
        self._service = AstService(AstConfig(), repo_path=self._root)
        return self._service

    def _ensure_index(self, *, refresh: bool) -> SymbolIndex | None:
        svc = self._ensure_service()
        if svc is None:
            return None
        if svc.index is None or refresh:
            svc.build_index()
        return svc.index

    def _resolve(self, path: str) -> Path | None:
        if not path:
            return None
        p = Path(path)
        if p.is_absolute():
            return p
        if self._root is not None:
            return self._root / p
        return p


# ---------- standalone helpers (back-compat for legacy callers) ----------

class _AstQueryHelpers:
    """Static helpers shared across :class:`AstQueryTool` modes."""

    @staticmethod
    def list_top_level(tree: ast.AST) -> list[dict]:
        out: list[dict] = []
        for node in getattr(tree, "body", []):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                out.append({
                    "name": node.name,
                    "kind": type(node).__name__,
                    "line": node.lineno,
                })
        return out

    @staticmethod
    def find_defs(tree: ast.AST, name: str) -> list[dict]:
        out: list[dict] = []
        for node in ast.walk(tree):
            if (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                and node.name == name
            ):
                out.append({
                    "name": node.name,
                    "kind": type(node).__name__,
                    "line": node.lineno,
                })
        return out

    @staticmethod
    def find_refs(tree: ast.AST, name: str) -> list[dict]:
        out: list[dict] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id == name:
                out.append({"kind": "Name", "line": node.lineno, "col": node.col_offset})
            elif isinstance(node, ast.Attribute) and node.attr == name:
                out.append({
                    "kind": "Attribute",
                    "line": node.lineno,
                    "col": node.col_offset,
                })
        return out

    @staticmethod
    def sym_to_dict(sym: Any) -> dict:
        return {
            "fqn":         sym.fqn,
            "name":        sym.name,
            "kind":        sym.kind,
            "lang":        sym.lang,
            "file":        sym.file,
            "start_line":  sym.start_line,
            "end_line":    sym.end_line,
            "is_test":     sym.is_test,
            "is_exported": sym.is_exported,
            "complexity":  sym.complexity,
            "decorators":  list(sym.decorators),
            "docstring":   sym.docstring or "",
        }

    @staticmethod
    def resolve_class_fqn(idx: SymbolIndex, name_or_fqn: str) -> str:
        """Promote a short class name to its FQN when unambiguous.

        The :class:`SymbolIndex` keys ``subclasses`` / ``bases`` by fully
        qualified names. Callers often pass ``Base`` rather than
        ``pkg.mod.Base``. When exactly one class with that short name
        exists, return its FQN; otherwise return the original token so
        misses stay honest.
        """
        if name_or_fqn in idx.by_fqn:
            return name_or_fqn
        if name_or_fqn in idx.subclasses or name_or_fqn in idx.bases:
            return name_or_fqn
        candidates = [s for s in idx.by_name.get(name_or_fqn, ()) if s.kind == "class"]
        if len(candidates) == 1:
            return candidates[0].fqn
        return name_or_fqn
