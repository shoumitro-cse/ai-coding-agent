"""index/scip.py — `ScipGraph` (plan §1.10).

SCIP — **Source Code Intelligence Protocol** (by Sourcegraph).
Vector search finds *similar* code; SCIP finds the *exact* definition
of a symbol and every call site, across languages, with correct
resolution of imports, generics, and overloads.

This module is **graceful** — if ``scip_pb2`` isn't installed, every
method returns an empty result instead of crashing.
The agent still works, just without cross-file go-to-def.

Per the OOP rule (no free helpers in the public namespace), the
former ``load_scip`` / ``goto_definition`` / ``find_references`` free
functions are now methods on :class:`ScipGraph`.

Runtime state diagram::

    ScipGraph(path="index.scip")
      │
      ├─ __init__  ──▶ _load(path) ──▶ scip_pb2.Index.FromString(bytes)
      │                                   └─ idx.documents[] (per-file symbols)
      │
      ├─ goto_definition(file, line, col)
      │    ├─ scan idx.documents for file match
      │    ├─ find occurrence at (line, col)
      │    │    ├─ is Definition? ──▶ return {file, line, symbol}
      │    │    └─ is Reference?  ──▶ target_symbol = occ.symbol
      │    └─ scan all documents for target_symbol Definition
      │         └─ return {file, line, symbol}
      │
      ├─ find_references(symbol)
      │    └─ scan all documents for non-Definition occurrences
      │         └─ return [{file, line}, ...]
      │
      ├─ ensure_scip_pb2()  ──▶ auto-generate scip_pb2.py from scip.proto
      │
      └─ ensure_index(repo)  ──▶ run scip-python to create index.scip

Setup (two separate steps):

1. Generate ``scip_pb2.py`` (the protobuf reader — needed at runtime)::

       pip install grpcio-tools
       curl -LO https://raw.githubusercontent.com/sourcegraph/scip/main/scip.proto
       python -m grpc_tools.protoc -I. --python_out=src/agent/index scip.proto

2. Generate ``index.scip`` (the code graph — needed per repo)::

       npm install -g @sourcegraph/scip-python
       scip-python index . --project-name=<your-project>

For more details, visit https://github.com/sourcegraph/scip-python

Example — how SCIP helps the RAG pipeline::

    # 1. Vector search retrieves products/views.py (mentions "Product"):
    #    from .models import Product
    #    class ProductViewSet(viewsets.ModelViewSet):
    #        queryset = Product.objects.all()
    #
    # 2. Stage 8 (GraphExpander) extracts identifiers: Product, ProductSerializer
    #    For each, it queries the SCIP index via _defs_for("Product").
    #
    # 3. SCIP resolves exactly: Product → products/models.py line 3
    #    (not a similarity guess — it parsed the import graph at index time).
    #
    # 4. An extra Hit(source="graph", graph_pulled=True) is injected,
    #    so the LLM sees both the view AND the model definition.
    #
    # Without SCIP, the LLM only gets the view and must guess the fields.
    # With SCIP, it knows Product has name, description, price, etc.

    
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

try:
    from . import scip_pb2 as _scip                   # type: ignore
    _HAS_SCIP = True
except ImportError:                                   # pragma: no cover
    try:
        import scip_pb2 as _scip                      # type: ignore
        _HAS_SCIP = True
    except ImportError:
        _scip = None                                  # type: ignore
        _HAS_SCIP = False


class ScipGraph:
    """Object-oriented facade over a parsed SCIP code-graph index."""

    def __init__(self, path: str | Path = "index.scip") -> None:
        self.path = Path(path)
        self.idx  = self._load(self.path)

    @property
    def available(self) -> bool:
        return self.idx is not None

    def reload(self) -> None:
        self.idx = self._load(self.path)

    # ----- public queries --------------------------------------------

    def goto_definition(self, file: str, line: int, col: int) -> dict | None:
        """Resolve ``file:line:col`` to the symbol's definition site."""
        idx = self.idx
        if idx is None or not _HAS_SCIP:
            return None
        target_symbol: str | None = None
        for doc in idx.documents:
            if doc.relative_path != file:
                continue
            for occ in doc.occurrences:
                r = occ.range
                # SCIP ranges: [start_line, start_col, end_col] (single-line)
                # or [start_line, start_col, end_line, end_col].
                if len(r) >= 3 and r[0] == line - 1 and r[1] <= col <= r[2]:
                    if occ.symbol_roles & _scip.SymbolRole.Definition:
                        return {"file": file, "line": r[0] + 1,
                                "symbol": occ.symbol}
                    target_symbol = occ.symbol
                    break
            if target_symbol:
                break
        if target_symbol is None:
            return None
        for doc in idx.documents:
            for occ in doc.occurrences:
                if (occ.symbol == target_symbol and
                        occ.symbol_roles & _scip.SymbolRole.Definition):
                    return {"file": doc.relative_path,
                            "line": occ.range[0] + 1,
                            "symbol": target_symbol}
        return None

    def find_references(self, symbol: str) -> list[dict]:
        """Every non-definition occurrence of ``symbol``."""
        idx = self.idx
        if idx is None or not _HAS_SCIP:
            return []
        out: list[dict] = []
        for doc in idx.documents:
            for occ in doc.occurrences:
                if occ.symbol != symbol:
                    continue
                if occ.symbol_roles & _scip.SymbolRole.Definition:
                    continue
                out.append({"file": doc.relative_path,
                            "line": occ.range[0] + 1})
        return out

    # ----- internals -------------------------------------------------

    @staticmethod
    def ensure_scip_pb2(target_dir: Path | None = None) -> bool:
        """Auto-generate ``scip_pb2.py`` if missing. Returns True on success."""
        if _HAS_SCIP:
            return True
        if target_dir is None:
            target_dir = Path(__file__).resolve().parent
        pb2 = target_dir / "scip_pb2.py"
        if pb2.exists():
            return True

        # Need grpcio-tools for the python protoc compiler.
        try:
            import grpc_tools  # noqa: F401
        except ImportError:
            sys.stderr.write("scip: installing grpcio-tools...\n")
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", "grpcio-tools", "-q"],
            )

        # Download scip.proto to a temp location.
        import tempfile, urllib.request  # noqa: E401
        proto_url = "https://raw.githubusercontent.com/sourcegraph/scip/main/scip.proto"
        with tempfile.TemporaryDirectory() as tmp:
            proto_path = Path(tmp) / "scip.proto"
            sys.stderr.write("scip: downloading scip.proto...\n")
            urllib.request.urlretrieve(proto_url, str(proto_path))

            sys.stderr.write(f"scip: generating scip_pb2.py → {target_dir}\n")
            subprocess.check_call([
                sys.executable, "-m", "grpc_tools.protoc",
                f"-I{tmp}", f"--python_out={target_dir}", str(proto_path),
            ])

        return pb2.exists()

    @staticmethod
    def ensure_index(repo_root: Path, output: Path | None = None,
                     project_name: str = "project") -> bool:
        """Auto-generate ``index.scip`` if missing. Returns True on success."""
        if output is None:
            output = repo_root / "index.scip"
        if output.exists():
            return True

        # Requires npx (Node.js).
        if not shutil.which("npx"):
            sys.stderr.write("scip: npx not found — install Node.js to auto-generate index.scip\n")
            return False

        sys.stderr.write(f"scip: generating {output} (this may take a moment)...\n")
        try:
            subprocess.check_call(
                ["npx", "-y", "@sourcegraph/scip-python", "index", str(repo_root),
                 "--project-name", project_name, "--project-version", "0.0.0",
                 "--output", str(output)],
                cwd=str(repo_root),
            )
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            sys.stderr.write(f"scip: index generation failed — {e}\n")
            # Clean up empty/broken output so we don't load a 0-doc graph.
            if output.exists() and output.stat().st_size < 1024:
                output.unlink(missing_ok=True)
            return False
        return output.exists()

    @staticmethod
    def _load(path: str | Path) -> Any | None:
        """Return a parsed SCIP ``Index`` or ``None`` if unavailable."""
        if not _HAS_SCIP:
            return None
        p = Path(path)
        if not p.exists():
            return None
        try:
            idx = _scip.Index()
            idx.ParseFromString(p.read_bytes())
            return idx
        except (OSError, Exception):                  # pragma: no cover
            return None


__all__ = ["ScipGraph"]
