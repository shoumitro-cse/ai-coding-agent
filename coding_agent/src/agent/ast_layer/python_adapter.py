"""ast_layer/python_adapter.py — `PythonParser`, `PythonScopeBuilder`,
`PythonCallGraphExtractor`, `CalleeResolver` (plan §3.5/§3.6.3/§3.8).

Class-based implementation. Free-function names (`parse_python`,
`python_scope`, `python_call_edges`, `resolve_callees`) are kept as
back-compat shims at the bottom of the module.
"""
from __future__ import annotations

import ast

from .types import Symbol


# ---------- shared AST helpers ----------

class _AstUtils:
    """Pure helpers used by every Python visitor."""

    DECISION_NODES: tuple[type, ...] = (
        ast.If, ast.For, ast.AsyncFor, ast.While,
        ast.ExceptHandler, ast.With, ast.AsyncWith,
        ast.BoolOp, ast.IfExp,
    )
    if hasattr(ast, "Match"):
        DECISION_NODES = (*DECISION_NODES, ast.Match)

    TEST_DIRS = {"tests", "test", "__tests__", "spec", "specs"}

    @staticmethod
    def unparse(n: ast.AST | None) -> str:
        if n is None:
            return ""
        if hasattr(ast, "unparse"):
            try:
                return ast.unparse(n)
            except Exception:
                return ""
        return ""

    @staticmethod
    def end(n: ast.AST) -> int:
        return getattr(n, "end_lineno", None) or getattr(n, "lineno", 1)

    @staticmethod
    def docstring(n: ast.AST) -> str | None:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
            return ast.get_docstring(n)
        return None

    @classmethod
    def args(cls, n: ast.FunctionDef | ast.AsyncFunctionDef) -> list[dict]:
        out: list[dict] = []
        a = n.args
        defaults = [None] * (len(a.args) - len(a.defaults)) + [cls.unparse(d) for d in a.defaults]
        for arg, dflt in zip(a.args, defaults):
            out.append({
                "name":    arg.arg,
                "type":    cls.unparse(arg.annotation) if arg.annotation else None,
                "default": dflt,
                "kind":    "positional",
            })
        if a.vararg:
            out.append({"name": a.vararg.arg, "kind": "vararg"})
        for arg in a.kwonlyargs:
            out.append({
                "name": arg.arg,
                "type": cls.unparse(arg.annotation) if arg.annotation else None,
                "kind": "keyword",
            })
        if a.kwarg:
            out.append({"name": a.kwarg.arg, "kind": "kwarg"})
        return out

    @classmethod
    def complexity(cls, n: ast.AST) -> int:
        c = 1
        for sub in ast.walk(n):
            if isinstance(sub, cls.DECISION_NODES):
                c += 1
        return c

    @staticmethod
    def is_exported(name: str) -> bool:
        return not name.startswith("_")

    @classmethod
    def is_test(cls, file: str, name: str) -> bool:
        if name.startswith("test_") or name.endswith("_test") or name.endswith("Test"):
            return True
        parts = file.replace("\\", "/").split("/")
        return any(p in cls.TEST_DIRS for p in parts)


# ---------- main extractor ----------

class PythonParser:
    """Extract :class:`Symbol` records from Python source via stdlib ``ast``."""

    def __init__(self, file: str, source: str, *, module_fqn: str = "") -> None:
        self.file = file
        self.source = source
        self.module_fqn = module_fqn
        self._symbols: list[Symbol] = []

    def parse(self) -> list[Symbol]:
        try:
            tree = ast.parse(self.source)
        except SyntaxError:
            return []

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._emit_func(node, parent_fqn="", kind="function")
            elif isinstance(node, ast.ClassDef):
                self._emit_class(node)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    self._symbols.append(Symbol(
                        kind="import",
                        name=alias.asname or alias.name,
                        fqn=alias.name,
                        lang="python", file=self.file,
                        start_line=node.lineno, end_line=node.lineno,
                    ))
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for alias in node.names:
                    fqn = f"{mod}.{alias.name}".strip(".") if alias.name != "*" else mod
                    self._symbols.append(Symbol(
                        kind="import",
                        name=alias.asname or alias.name,
                        fqn=fqn,
                        lang="python", file=self.file,
                        start_line=node.lineno, end_line=node.lineno,
                    ))
        return self._symbols

    def _emit_func(self, node, parent_fqn: str, kind: str) -> None:
        name = node.name
        if parent_fqn:
            fqn = f"{parent_fqn}.{name}"
        else:
            fqn = f"{self.module_fqn}.{name}".lstrip(".") if self.module_fqn else name
        self._symbols.append(Symbol(
            kind=kind, name=name, fqn=fqn, lang="python", file=self.file,
            start_line=node.lineno, end_line=_AstUtils.end(node),
            args=_AstUtils.args(node),
            returns=_AstUtils.unparse(node.returns) if node.returns else None,
            docstring=_AstUtils.docstring(node),
            decorators=[_AstUtils.unparse(d) for d in node.decorator_list],
            is_async=isinstance(node, ast.AsyncFunctionDef),
            is_exported=_AstUtils.is_exported(name),
            is_test=_AstUtils.is_test(self.file, name),
            complexity=_AstUtils.complexity(node),
        ))

    def _emit_class(self, node: ast.ClassDef) -> None:
        cls_fqn = (
            f"{self.module_fqn}.{node.name}".lstrip(".") if self.module_fqn else node.name
        )
        self._symbols.append(Symbol(
            kind="class", name=node.name, fqn=cls_fqn,
            lang="python", file=self.file,
            start_line=node.lineno, end_line=_AstUtils.end(node),
            parents=[_AstUtils.unparse(b) for b in node.bases],
            decorators=[_AstUtils.unparse(d) for d in node.decorator_list],
            docstring=_AstUtils.docstring(node),
            is_exported=_AstUtils.is_exported(node.name),
            is_test=_AstUtils.is_test(self.file, node.name),
        ))
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._emit_func(item, parent_fqn=cls_fqn, kind="method")


# ---------- scope + import resolver (§3.6.3) ----------

class PythonScopeBuilder:
    """Build ``{local_name: fully_qualified_name}`` for module-level scope."""

    def __init__(self, file: str, source: str, *, module_fqn: str) -> None:
        self.file = file
        self.source = source
        self.module_fqn = module_fqn

    def build(self) -> dict[str, str]:
        try:
            tree = ast.parse(self.source)
        except SyntaxError:
            return {}

        scope: dict[str, str] = {}
        pkg_parts = self.module_fqn.split(".") if self.module_fqn else []

        for node in tree.body:
            if isinstance(node, ast.Import):
                for a in node.names:
                    local = a.asname or a.name.split(".", 1)[0]
                    scope[local] = a.name
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if node.level:
                    base = pkg_parts[: max(0, len(pkg_parts) - node.level)]
                    mod = ".".join([*base, mod] if mod else base)
                for a in node.names:
                    local = a.asname or a.name
                    if a.name == "*":
                        scope[local] = mod
                    else:
                        scope[local] = f"{mod}.{a.name}".strip(".")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                scope[node.name] = (
                    f"{self.module_fqn}.{node.name}".lstrip(".") if self.module_fqn else node.name
                )
            elif isinstance(node, ast.ClassDef):
                scope[node.name] = (
                    f"{self.module_fqn}.{node.name}".lstrip(".") if self.module_fqn else node.name
                )
        return scope


# ---------- call graph (§3.8) ----------

class PythonCallGraphExtractor:
    """Walk a Python module and emit raw call edges."""

    def __init__(self, file: str, source: str, *, module_fqn: str = "") -> None:
        self.file = file
        self.source = source
        self.module_fqn = module_fqn
        self._edges: list[tuple[str, str, int]] = []

    def extract(self) -> list[tuple[str, str, int]]:
        try:
            tree = ast.parse(self.source)
        except SyntaxError:
            return []
        for node in tree.body:
            self._visit(node, self.module_fqn)
        return self._edges

    def _visit(self, node: ast.AST, scope: str) -> None:
        if isinstance(node, ast.ClassDef):
            new_scope = f"{scope}.{node.name}".lstrip(".") if scope else node.name
            for child in node.body:
                self._visit(child, new_scope)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            new_scope = f"{scope}.{node.name}".lstrip(".") if scope else node.name
            for child in node.body:
                self._visit(child, new_scope)
        else:
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    self._edges.append((scope, node.func.id, node.lineno))
                elif isinstance(node.func, ast.Attribute):
                    self._edges.append((scope, node.func.attr, node.lineno))
            for child in ast.iter_child_nodes(node):
                self._visit(child, scope)


class CalleeResolver:
    """Rewrite short callee names to FQNs using each file's import scope."""

    def __init__(self, defined_fqns: set[str]) -> None:
        self.defined_fqns = defined_fqns

    def resolve(
        self,
        edges_by_file: dict[str, list[tuple[str, str, int]]],
        imports_by_file: dict[str, list[Symbol]],
    ) -> list[tuple[str, str, str, int]]:
        out: list[tuple[str, str, str, int]] = []
        for file, edges in edges_by_file.items():
            imports = {sym.name: sym.fqn for sym in imports_by_file.get(file, [])}
            for caller, callee, line in edges:
                target = imports.get(callee, callee)
                out.append((caller, target if target in self.defined_fqns else callee, file, line))
        return out
