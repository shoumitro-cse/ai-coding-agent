"""core/rag/graph.py — :class:`GraphExpander` (plan §2.9.1).

Pull *defs* of symbols cited by surviving chunks into the context so
the LLM doesn't have to guess signatures.  Cody's "graph context" trick.

Three backends, tried in priority order controlled by ``use_scip``:

1. **ScipGraph** — SCIP (Source Code Intelligence Protocol) protobuf code graph (``index.scip``).
   Exact cross-file symbol definitions via ``.idx.documents``.
2. **SymbolIndex** — AST-based index (``by_name`` / ``by_fqn``).
   Richer data (snippets, FQNs, line ranges) but requires AST parsing.
3. **Legacy dict** — raw ``dict[symbol, list[occurrence]]`` mapping.

``use_scip=True``  (default): ScipGraph → SymbolIndex → legacy dict.
``use_scip=False``:            SymbolIndex → ScipGraph → legacy dict.

Runtime state diagram::

    run(hits)
      │
      ├─ for each hit: extract identifiers
      │    │
      │    └─ _defs_for(ident)
      │         │
      │         ├─ use_scip=True?
      │         │    ├─ _lookup_scip()      ──▶ found? return
      │         │    ├─ _lookup_symbol_index() ──▶ found? return
      │         │    └─ _lookup_legacy_dict()
      │         │
      │         └─ use_scip=False?
      │              ├─ _lookup_symbol_index() ──▶ found? return
      │              ├─ _lookup_scip()      ──▶ found? return
      │              └─ _lookup_legacy_dict()
      │
      └─ return hits + extras (capped at max_extra)

The expander never duplicates a chunk already in the result set,
never fans out beyond ``per_chunk`` extras per source chunk, and
caps total additions at ``max_extra``.
"""
from __future__ import annotations

from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from agent.ast_layer.index import SymbolIndex
    from agent.index.scip import ScipGraph

from .text import IdentifierExtractor
from .types import Hit


class GraphExpander:
    """Wrap a symbol index / SCIP map and emit defs as extra :class:`Hit`."""

    def __init__(self, symbol_index: SymbolIndex | dict | None, 
                 scip_graph: ScipGraph | None = None, use_scip: bool = True) -> None:
        # ScipGraph — SCIP protobuf code graph (fallback for cross-file symbol defs)
        self._scip_graph = scip_graph if use_scip else None
        # SymbolIndex — AST-based symbol index (preferred, exact FQN + cross-file refs)
        self._symbol_index = symbol_index

    # ---------- public ----------

    def run(self, hits: list[Hit], *, per_chunk: int = 3, max_extra: int = 8) -> list[Hit]:
        # Early exit: nothing to expand if no index or no input hits.
        if self._symbol_index is None or not hits:
            return list(hits)

        seen = {h.id for h in hits}          # deduplicate against existing hits
        extras: list[Hit] = []
        for h in hits:
            if len(extras) >= max_extra:      # global cap on total additions
                break
            # Extract identifiers from chunk text, skip the chunk's own symbol.
            idents = set(IdentifierExtractor.extract(h.text or "")) - {h.symbol or ""}
            added_for_chunk = 0
            for ident in idents:
                if added_for_chunk >= per_chunk or len(extras) >= max_extra:
                    break
                # Resolve each identifier to definition Hit(s) via backend dispatch.
                for hit in self._defs_for(ident):
                    if hit.id in seen:
                        continue
                    extras.append(hit)
                    seen.add(hit.id)
                    added_for_chunk += 1
                    if added_for_chunk >= per_chunk:
                        break
        print(f"GraphExpander: pulled {len(extras)} extra hits for {len(hits)} input hits")
        # print("GraphExpander: hits: ", hits)
        return list(hits) + extras

    # ---------- backend dispatch ----------

    def _defs_for(self, name: str) -> list[Hit]:
        # Dispatch based on use_scip flag set at construction time.
        if self._use_scip:
            return self._try_scip_then_symbol(name)
        return self._try_symbol_then_scip(name)

    def _try_scip_then_symbol(self, name: str) -> list[Hit]:
        """use_scip=True → ScipGraph first, SymbolIndex fallback."""
        # SCIP has exact cross-file definition data from protobuf index.
        out = self._lookup_scip(name)
        
        if out:
            return out
        # Fall back to AST-based SymbolIndex if SCIP didn't find it.
        out = self._lookup_symbol_index(name)
        
        if out:
            return out
        
        return self._lookup_legacy_dict(name)

    def _try_symbol_then_scip(self, name: str) -> list[Hit]:
        """use_scip=False → SymbolIndex first, ScipGraph fallback."""
        
        # SymbolIndex has richer AST data (snippets, FQNs, line ranges),
        # so prefer it when SCIP is disabled or unavailable.
        out = self._lookup_symbol_index(name)
        if out:
            return out
        # Fall back to SCIP protobuf if SymbolIndex didn't find it.
        out = self._lookup_scip(name)
        if out:
            return out
        
        return self._lookup_legacy_dict(name)

    # ---------- individual backend lookups ----------

    def _lookup_symbol_index(self, name: str) -> list[Hit]:
        """AST-based SymbolIndex: by_name then by_fqn."""
        # by_name: short name → list of Symbol; take up to 2 matches.
        by_name = getattr(self._symbol_index, "by_name", None)
        if by_name is not None:
            results = [self._sym_to_hit(s) for s in by_name.get(name, [])[:2]]
            if results:
                return results
        # by_fqn: exact fully-qualified name → single Symbol.
        by_fqn = getattr(self._symbol_index, "by_fqn", None)
        if by_fqn is not None and name in by_fqn:
            return [self._sym_to_hit(by_fqn[name])]
        return []

    def _lookup_scip(self, name: str) -> list[Hit]:
        """SCIP protobuf code graph: search .idx.documents for definitions.

        Example output for _defs_for("Product")::

            [Hit(id='scip::products/models.py::2', path='products/models.py',
                  span=(3, 14), symbol='Product', source='graph', graph_pulled=True)]

        Example output for _defs_for("ProductSerializer")::

            [Hit(id='scip::products/serializers.py::3', path='products/serializers.py',
                  span=(4, 24), symbol='ProductSerializer', source='graph', graph_pulled=True)]
        """
        # Pick whichever backend has .idx (prefer dedicated _scip_graph).
        graph_backend = self._scip_graph or self._symbol_index
        idx = getattr(graph_backend, "idx", None)
        if idx is None or not hasattr(idx, "documents"):
            return []
        out: list[Hit] = []
        for doc in idx.documents:
            for occ in doc.occurrences:
                # Strip trailing # (class/method) or . (module) from SCIP symbol.
                cleaned = occ.symbol.rstrip("#.")
                # Extract short name: "blog/models.py/Post" → "Post"
                short = cleaned.rsplit("/", 1)[-1].rsplit(".", 1)[-1]
                if short != name:
                    continue
                if not (occ.symbol_roles & 1):  # bit 0 = Definition
                    continue
                r = occ.range
                out.append(Hit(
                    id=f"scip::{doc.relative_path}::{r[0]}",
                    path=doc.relative_path,
                    span=(int(r[0]) + 1, int(r[2]) + 1 if len(r) > 2 else int(r[0]) + 2),
                    symbol=short,
                    kind="symbol",
                    source="graph",
                    graph_pulled=True,
                ))
                break
        return out

    def _lookup_legacy_dict(self, name: str) -> list[Hit]:
        """SCIP-style dict mapping (legacy): dict[symbol, list[occurrence]]."""
        if not isinstance(self._symbol_index, dict):
            return []
        out: list[Hit] = []
        for sym, occs in self._symbol_index.items():
            # Same symbol name extraction as _lookup_scip.
            cleaned = sym.rstrip("#.")
            short = cleaned.rsplit("/", 1)[-1].rsplit(".", 1)[-1]
            if short != name:
                continue
            for o in occs:
                if not (getattr(o, "symbol_roles", 0) & 1):
                    continue
                rng = getattr(o, "range", (0, 0, 0, 0))
                out.append(Hit(
                    id=f"scip::{getattr(o, 'path', '')}::{rng[0]}",
                    path=getattr(o, "path", ""),
                    span=(int(rng[0]) + 1, int(rng[2]) + 1),
                    symbol=short,
                    kind="symbol",
                    source="graph",
                    graph_pulled=True,
                ))
                break
        return out

    @staticmethod
    def _sym_to_hit(sym: Any) -> Hit:
        """Convert a SymbolIndex Symbol object into a Hit for the pipeline."""
        path = getattr(sym, "file", "") or getattr(sym, "path", "")
        s    = int(getattr(sym, "start_line", 1) or 1)
        e    = int(getattr(sym, "end_line", s) or s)
        fqn  = getattr(sym, "fqn", None) or getattr(sym, "name", "")
        return Hit(
            id=f"graph::{fqn}",
            path=str(path),
            span=(s, e),
            text=getattr(sym, "snippet", "") or "",
            kind=getattr(sym, "kind", "symbol"),
            lang=getattr(sym, "lang", ""),
            symbol=str(fqn) if fqn else None,
            source="graph",
            graph_pulled=True,
        )
