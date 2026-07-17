"""patch/ast_apply.py — `AstApplier`. Symbol-anchored body replacement (plan §4.8.3).

FQN syntax for the built-in resolver: ``<repo-relative .py path>::<dotted.name>``,
e.g. ``src/foo.py::Bar.method``. An optional §3 SymbolIndex (must expose
``by_fqn[fqn]`` with ``.file/.start_line/.end_line``) can be injected to
skip the stdlib resolver.
"""
from __future__ import annotations

import ast
import textwrap
from dataclasses import dataclass
from pathlib import Path

from agent.patch.atomic import AtomicWriter
from agent.patch.file_style import FileStyle


@dataclass
class _Symbol:
    file:       str
    start_line: int          # 1-based, inclusive
    end_line:   int          # 1-based, inclusive


class AstApplier:
    def __init__(self, repo: Path, symbol_index=None) -> None:
        self.repo = repo
        self.idx  = symbol_index

    # ----- stdlib resolver -----
    @staticmethod
    def _walk_named(tree: ast.AST):
        def visit(node: ast.AST, prefix: str):
            for child in getattr(node, "body", []) or []:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    name = f"{prefix}.{child.name}" if prefix else child.name
                    yield name, child
                    yield from visit(child, name)
        yield from visit(tree, "")

    @classmethod
    def _resolve_symbol(cls, repo: Path, fqn: str) -> _Symbol | None:
        if "::" not in fqn:
            return None
        rel, dotted = fqn.split("::", 1)
        p = (repo / rel)
        if not p.is_file() or p.suffix != ".py":
            return None
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"),
                             filename=str(p))
        except SyntaxError:
            return None
        for name, node in cls._walk_named(tree):
            if name == dotted:
                end = getattr(node, "end_lineno", node.lineno)
                return _Symbol(file=rel, start_line=node.lineno, end_line=end)
        return None

    # ----- splice -----
    @staticmethod
    def _splice(repo: Path, sym, new_body: str) -> dict:
        p = repo / sym.file
        style = FileStyle.of(p)
        lines = p.read_text(encoding=style.encoding,
                            errors="replace").splitlines(keepends=True)
        head     = "".join(lines[: sym.start_line - 1])
        def_line = lines[sym.start_line - 1]
        tail     = "".join(lines[sym.end_line:])
        body = textwrap.dedent(new_body).rstrip("\n")
        base = len(def_line) - len(def_line.lstrip())
        indented = textwrap.indent(body, " " * (base + 4)) + "\n"
        AtomicWriter.write_text(p, head + def_line + indented + tail, style=style)
        return {"ok": True, "path": sym.file,
                "lines": (sym.start_line, sym.end_line)}

    def replace_body(self, fqn: str, new_body: str) -> dict:
        if self.idx is not None and hasattr(self.idx, "by_fqn"):
            sym = self.idx.by_fqn.get(fqn)
            if sym is None:
                return {"ok": False, "reason": f"symbol-not-found: {fqn}"}
            r = AstApplier._splice(self.repo, sym, new_body)
            r["fqn"] = fqn
            return r
        sym = AstApplier._resolve_symbol(self.repo, fqn)
        if sym is None:
            return {"ok": False, "reason": f"symbol-not-found: {fqn}"}
        r = AstApplier._splice(self.repo, sym, new_body)
        r["fqn"] = fqn
        return r
