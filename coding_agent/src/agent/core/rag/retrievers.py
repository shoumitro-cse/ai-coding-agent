"""core/rag/retrievers.py — the four parallel retrievers (plan §2.1).

Every retriever implements the same one-method protocol:

    .run(query: str, k: int) -> list[Hit]

so :class:`RagPipeline` can iterate over a homogeneous list and fan
them out with :class:`concurrent.futures.ThreadPoolExecutor`. Each
retriever stamps ``Hit.source`` with its own name so RRF can preserve
provenance through fusion.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Iterable, Protocol

from agent.index.bm25 import BM25Index
from agent.index.embedder import Embedder
from agent.index.store import VectorStore

from .cache import QueryEmbedCache
from .text import IdentifierExtractor
from .types import Hit


class Retriever(Protocol):
    name: str
    def run(self, query: str, k: int) -> list[Hit]: ...


# ---------- shared metadata adapter ----------

class _MetaAdapter:
    """Static helpers for turning ``(doc_id, meta)`` rows into :class:`Hit`."""

    @staticmethod
    def to_hit(doc_id: str, meta: dict, *, score: float, source: str,
               rank: int) -> Hit:
        span = meta.get("span") or (
            meta.get("start_line", 0), meta.get("end_line", 0)
        )
        span = (int(span[0]), int(span[1]))
        return Hit(
            id=doc_id,
            path=meta.get("path", ""),
            span=span,
            text=meta.get("text", "") or meta.get("content", "") or "",
            score=float(score),
            kind=meta.get("kind", "code"),
            lang=meta.get("lang", ""),
            symbol=meta.get("symbol"),
            source=source,
            rank=rank,
            mtime_ns=int(meta.get("mtime_ns", 0) or 0),
        )

    @staticmethod
    def store_meta(store: VectorStore, doc_id: str) -> dict | None:
        getter = getattr(store, "get_meta", None)
        if callable(getter):
            return getter(doc_id)
        return None


# ---------- 2.1.1 dense ----------

class DenseRetriever:
    """
    Vector-store ANN over the §1 embeddings.
    
    DenseRetriever.run("the Product class", k=30)
    │
    ├─ cache.get("the Product class", "all-MiniLM-L6-v2")
    │    → key = sha1("the Product class|all-MiniLM-L6-v2")
    │    → SELECT from qembed.sqlite → no row → returns None
    │
    ├─ vec is None → call embedder.embed(["the Product class"])
    │    → [0.012, -0.34, 0.87, ...]   (384-dim float32 vector)
    │
    ├─ cache.put("the Product class", "all-MiniLM-L6-v2", vec)
    │    → INSERT into qembed.sqlite (key, vec as float32 blob)
    │
    └─ vector_store.search(vec, k=30) → ranked hits
    """

    name = "dense"

    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        *,
        embed_cache: QueryEmbedCache | None = None,
    ) -> None:
        self._emb = embedder
        self._vs  = store
        self._cache = embed_cache
        self._model_id: str = getattr(embedder, "_model_name", type(embedder).__name__)

    def run(self, query: str, k: int) -> list[Hit]:
        vec: list[float] | None = None
        
        print(f"cache: {self._cache}, model_id: {self._model_id}")
        if self._cache is not None:
            vec = self._cache.get(query, self._model_id)
            print(f"cache hit for query '{query}': {vec is not None}")
            print("cache Embedder vec: ", vec)
        
        if vec is None:
            vecs = self._emb.embed([query])
            if not vecs:
                return []
            vec = vecs[0]
            if self._cache is not None:
                self._cache.put(query, self._model_id, vec)
        
        rows = self._vs.search(vec, k=k)

        out: list[Hit] = []
        for rank, (doc_id, score) in enumerate(rows):
            meta = _MetaAdapter.store_meta(self._vs, doc_id)
            if meta is None:
                continue
            out.append(_MetaAdapter.to_hit(doc_id, meta, score=score,
                                           source=self.name, rank=rank))
        return out


# ---------- 2.1.2 BM25 / sparse ----------

class BM25Retriever:
    """Backend-agnostic sparse retrieval; default = ``FastembedBM25Index``."""

    name = "bm25"

    def __init__(self, bm25: BM25Index, store: VectorStore | None = None,
                 stopwords: Iterable[str] = ()) -> None:
        self._bm25 = bm25
        self._vs   = store
        self._stop = tuple(stopwords)

    def run(self, query: str, k: int) -> list[Hit]:
        cleaned = self.clean_query(query, self._stop) if self._stop else query
        rows = self._bm25.search(cleaned, k=k)
        out: list[Hit] = []
        for rank, (doc_id, score) in enumerate(rows):
            meta = _MetaAdapter.store_meta(self._vs, doc_id) if self._vs is not None else None
            if meta is None:
                # BM25-only hit: try to recover ``path`` and ``span`` from
                # the doc_id (chunker emits ``path:start-end``). If the
                # id isn't parseable we drop the hit — a path-less Hit
                # contributes no context downstream and only takes a
                # result slot.
                parsed = self._parse_doc_id(doc_id)
                if parsed is None:
                    continue
                path, span = parsed
                out.append(Hit(
                    id=doc_id, path=path, span=span,
                    score=float(score), source=self.name, rank=rank,
                ))
                continue
            out.append(_MetaAdapter.to_hit(doc_id, meta, score=score,
                                           source=self.name, rank=rank))
        return out

    @staticmethod
    def _parse_doc_id(doc_id: str) -> tuple[str, tuple[int, int]] | None:
        """Parse ``path:start-end`` doc ids; return ``None`` when the id
        doesn't match (e.g. tests using opaque ids)."""
        if not doc_id or ":" not in doc_id:
            return None
        path, _, tail = doc_id.rpartition(":")
        if not path or "-" not in tail:
            return None
        a, _, b = tail.partition("-")
        try:
            return path, (int(a), int(b))
        except ValueError:
            return None

    @staticmethod
    def clean_query(query: str, stopwords: Iterable[str]) -> str:
        """Drop stopwords for sparse retrieval; never return an empty string."""
        stop = {w.lower() for w in stopwords}
        keep = [t for t in query.split() if t.lower() not in stop]
        return " ".join(keep) or query


# ---------- 2.1.3 symbol exact-match ----------

class SymbolRetriever:
    """Exact-name lookup over the §3 :class:`SymbolIndex` (or SCIP map).

    Accepts either:
    - an :class:`agent.ast_layer.SymbolIndex` (uses ``by_name`` /
      ``by_fqn``), or
    - a plain ``dict[str, list[Symbol-like]]`` keyed by short name.
    """

    name = "symbol"

    def __init__(self, symbol_index: Any) -> None:
        self._idx = symbol_index

    def run(self, query: str, k: int) -> list[Hit]:
        if self._idx is None:
            return []
        names = IdentifierExtractor.extract(query)
        if not names:
            return []

        out: list[Hit] = []
        rank = 0
        for n in names:
            for sym in self._lookup(n):
                if rank >= k:
                    break
                out.append(self._sym_to_hit(sym, rank))
                rank += 1
            if rank >= k:
                break
        return out

    # ---------- internals ----------

    def _lookup(self, name: str) -> list[Any]:
        # SymbolIndex shape from §3
        by_name = getattr(self._idx, "by_name", None)
        if by_name is not None:
            return list(by_name.get(name, []))
        # FQN index
        by_fqn = getattr(self._idx, "by_fqn", None)
        if by_fqn is not None and name in by_fqn:
            return [by_fqn[name]]
        # Plain dict
        if isinstance(self._idx, dict):
            return list(self._idx.get(name, []))
        return []

    @staticmethod
    def _sym_to_hit(sym: Any, rank: int) -> Hit:
        # Tolerate any duck-type that has the §3 Symbol fields.
        path = getattr(sym, "file", "") or getattr(sym, "path", "")
        s = getattr(sym, "start_line", 1)
        e = getattr(sym, "end_line", s)
        fqn = getattr(sym, "fqn", None) or getattr(sym, "name", "")
        return Hit(
            id=f"sym::{fqn}",
            path=str(path),
            span=(int(s), int(e)),
            text=getattr(sym, "snippet", "") or "",
            score=1.0,
            kind=getattr(sym, "kind", "symbol"),
            lang=getattr(sym, "lang", ""),
            symbol=str(fqn) if fqn else None,
            source=SymbolRetriever.name,
            rank=rank,
            symbol_exact=True,
        )


# ---------- 2.1.5 ripgrep fallback ----------

class RipgrepRetriever:
    """Last-resort literal-string search over the working tree.

    Used when every other retriever returns zero hits. Slow (~100 ms /
    MLOC) but never empty. Silently degrades to *no hits* when the
    ``rg`` binary is missing.
    """

    name = "rg"

    def __init__(self, repo_path: str | Path = ".") -> None:
        self._repo = str(repo_path)
        self._has_rg = shutil.which("rg") is not None

    def run(self, query: str, k: int) -> list[Hit]:
        q = query.strip()
        if not q or not self._has_rg:
            return []
        try:
            proc = subprocess.run(
                ["rg", "--json", "-n", "-S", "--max-count", "3",
                 "--max-columns", "400", q, self._repo],
                capture_output=True, text=True, timeout=10,
            )
        except (subprocess.TimeoutExpired, OSError):
            return []
        out: list[Hit] = []
        rank = 0
        for line in proc.stdout.splitlines():
            if rank >= k:
                break
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("type") != "match":
                continue
            data = ev.get("data") or {}
            path = (data.get("path") or {}).get("text", "")
            ln   = data.get("line_number", 0)
            text = (data.get("lines") or {}).get("text", "")
            if not path or not ln:
                continue
            try:
                rel = str(Path(path).resolve().relative_to(Path(self._repo).resolve()))
            except (ValueError, OSError):
                rel = path
            out.append(Hit(
                id=f"rg::{rel}::{ln}",
                path=rel,
                span=(int(ln), int(ln)),
                text=text.rstrip("\n"),
                score=1.0,
                kind="code",
                source=self.name,
                rank=rank,
            ))
            rank += 1
        return out
