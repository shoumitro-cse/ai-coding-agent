"""

Run-time state diagram (ASCII) — `RagPipeline.search(query, k)`:

    search(query, k, history?, active_file(s)?, return_meta?)
                |
                v
    +-----------------------------+
    |  guard: empty query / k<=0  | ──► return [] / empty envelope
    +--------------+--------------+
                   |
                   v
    +-----------------------------+   hit
    | 0. result cache?            | ──────► return cached Hits[:k]
    |    key = query+head+version |        (or envelope if return_meta)
    |    +flags                   |
    +--------------+--------------+
                   | miss
                   v
    +-----------------------------+      QueryRewriter:
    | 1. rewrite query            |        decompose + optional HyDE
    |    → queries: list[str]     |        (LLM optional; pass-through ok)
    +--------------+--------------+
                   |
                   v
    +-----------------------------+      ThreadPoolExecutor fan-out:
    | 2. retrieve_many            |        Dense × BM25 × Symbol?
    |    every retriever × every  |        per query, k from RagConfig
    |    query in parallel        |
    +--------------+--------------+
                   |
                   v
    +-----------------------------+
    | 3. RRF fuse ranked lists    |
    +--------------+--------------+
                   |
        +----------+-----------+
        | empty?               |
        | yes → 3a. ripgrep    | ──► fused = rg.run(query, k_rg)
        | no  → continue       |
        +----------+-----------+
                   |
                   v
    +-----------------------------+
    | 4. CrossEncoder rerank      |   (skipped if reranker=None)
    |    top_n = k_rerank         |
    +--------------+--------------+
                   |
                   v
    +-----------------------------+   low confidence
    | 4a. CRAG gate? -------------|──────────────► rewrite once,
    +--------------+--------------+                re-retrieve, merge,
                   |                               rerank again
                   v
    +-----------------------------+
    | 5. boosts                   |   active-file / symbol-exact /
    |    RrfFuser.apply_boosts    |   mtime half-life
    +--------------+--------------+
                   |
                   v
    +-----------------------------+   git log mtime → exp half-life
    | 6. recency (RecencyBoost)   |   (no-op if disabled)
    +--------------+--------------+
                   |
                   v
    +-----------------------------+   λ-balanced novelty vs relevance
    | 7. MMR diversify            |   (skipped if mmr=None)
    +--------------+--------------+
                   |
                   v
    +-----------------------------+   1-hop SCIP / SymbolIndex defs
    | 8. graph expansion          |   (skipped if graph=None)
    +--------------+--------------+
                   |
                   v
    +-----------------------------+   adaptive_k if caller passed k<=0
    | 9. adaptive-k clip          |
    +--------------+--------------+
                   |
                   v
    +-----------------------------+   ContextPacker.expand → pad lines
    | 10. expand + highlight      |   ContextPacker.highlight → ★markers
    +--------------+--------------+
                   |
                   v
    +-----------------------------+   pack to token_budget;
    | 11. pack                    |   produces (kept, ctx_string)
    +--------------+--------------+
                   |
                   v
    +-----------------------------+
    | 12. write-through cache     |   (always; independent of return_meta)
    +--------------+--------------+
                   |
                   v
        return list[Hit]   OR   {results, context, queries_used,
        (return_meta=False)      timings_ms, k}  (return_meta=True)

Each stage that runs is timed into the `timings_ms` map (rewrite,
retrieve, fuse, rg_fallback, rerank, crag, mmr, graph, expand, pack).

Optional / default-constructed collaborators (cfg = `RagConfig()`):

  Required (positional)
    embedder        Embedder              dense vectors
    vector_store    VectorStore           ANN / cosine search
    bm25            BM25Index             sparse lexical retrieval

  Behaviour
    cfg             RagConfig             all knobs (k_*, λ, budgets,
                                          stage toggles); defaulted

  Wiring (kw-only; None = stage off / pass-through)
    symbol_index    Any                   SymbolRetriever + GraphExpander src
    scip_graph      Any                   alt graph source if no symbol_index
    repo_path       str|Path = "."        for ripgrep + recency + expand
    llm             Any                   used by QueryRewriter / CRAG
    reranker        Any                   inject custom; else default built
                                          from cfg.rerank_model when
                                          cfg.use_rerank is True

  Legacy back-compat kwargs
    rrf_k           int                   overrides cfg.rrf_k
    candidate_k     int                   overrides cfg.k_dense / k_sparse

  Built internally (always; some are no-ops when toggles off)
    _rewriter       QueryRewriter         (use_hyde / use_rewrite from cfg)
    _fuser          RrfFuser              k = cfg.rrf_k
    _mmr            MmrDiversifier|None   only if cfg.use_mmr
    _graph          GraphExpander|None    only if cfg.use_graph and a
                                          symbol_index/scip_graph given
    _recency        RecencyBoost          half-life + max_boost from cfg
                                          (enabled flag from cfg.use_recency)
    _packer         ContextPacker         token_budget from cfg
    _crag           CragGate|None         only if cfg.use_crag
    _reranker       CrossEncoderReranker
                    | injected | None
    _retrievers     [DenseRetriever,
                     BM25Retriever,
                     SymbolRetriever?]    Symbol added iff symbol_index
    _rg             RipgrepRetriever      fallback when fusion is empty
    _embed_cache    QueryEmbedCache|None  best-effort; None on init failure
    _result_cache   QueryCache|None       TTL = cfg.cache_ttl_s
    _head           str                   index head/version stamps for
    _version        int                   cache invalidation

Returns ``list[Hit]`` (back-compat with the legacy ``RetrievedChunk``;
see :class:`agent.core.rag.types.Hit`), or a meta envelope if
``return_meta=True``.
"""
from __future__ import annotations

import contextlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from agent.index.bm25 import BM25Index
from agent.index.embedder import Embedder
from agent.index.store import VectorStore

from .cache import QueryCache, QueryEmbedCache
from .crag import CragGate
from .fuse import RrfFuser
from .graph import GraphExpander
from .mmr import MmrDiversifier
from .pack import ContextPacker
from .recency import RecencyBoost
from .rerank import CrossEncoderReranker
from .retrievers import (
    BM25Retriever,
    DenseRetriever,
    RipgrepRetriever,
    SymbolRetriever,
)
from .rewriter import QueryRewriter
from .types import Hit, RagConfig


class RagPipeline:
    """Orchestrate every retrieval stage behind a single :meth:`search`."""

    @staticmethod
    @contextlib.contextmanager
    def _timer(name: str, sink: dict[str, float]):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            sink[name] = round((time.perf_counter() - t0) * 1000.0, 1)

    def __init__(
        self,
        embedder:     Embedder,
        vector_store: VectorStore,
        bm25:         BM25Index,
        *,
        # New optional collaborators — None = stage disabled / pass-through
        cfg:          RagConfig | None = None,
        symbol_index: Any = None,
        scip_graph:   Any = None,
        repo_path:    str | Path = ".",
        llm:          Any = None,
        reranker:     Any = None,                       # accept legacy positional
        # Legacy back-compat kwargs
        rrf_k:        int | None = None,
        candidate_k:  int | None = None,
    ) -> None:
        cfg = cfg or RagConfig()
        if rrf_k is not None:
            cfg.rrf_k = max(1, rrf_k)
        if candidate_k is not None:
            cfg.k_dense = cfg.k_sparse = max(1, candidate_k)

        self._cfg = cfg
        self._emb = embedder
        self._vs  = vector_store
        self._bm25 = bm25
        self._repo = str(repo_path)

        # Stage objects — built once, reused.
        self._rewriter = QueryRewriter(llm=llm, use_hyde=None if cfg.use_hyde
                                       else False, use_decompose=cfg.use_rewrite)
        self._fuser  = RrfFuser(k=cfg.rrf_k)
        self._mmr    = MmrDiversifier(lam=cfg.mmr_lambda, embedder=embedder) \
                       if cfg.use_mmr else None
        self._graph  = GraphExpander(symbol_index, scip_graph) \
                       if (cfg.use_graph and (symbol_index or scip_graph)) else None
        self._recency = RecencyBoost(repo_path,
                                     half_life_days=cfg.recency_half_life_days,
                                     max_boost=cfg.recency_max_boost,
                                     enabled=cfg.use_recency)
        self._packer = ContextPacker(cfg.token_budget)
        self._crag   = CragGate(cfg.crag_threshold) if cfg.use_crag else None
        self._llm    = llm

        # Reranker: accept an injected one, else build the default if enabled.
        if reranker is not None:
            self._reranker = reranker
        elif cfg.use_rerank:
            self._reranker = CrossEncoderReranker(cfg.rerank_model)
        else:
            self._reranker = None

        # Caches — built before retrievers so DenseRetriever can use embed_cache.
        # Each cache is isolated so one failure doesn't disable the other.
        self._embed_cache: QueryEmbedCache | None = None
        self._result_cache: QueryCache | None = None
        try:
            self._embed_cache = QueryEmbedCache(cfg.embed_cache_path)
        except Exception:                              # noqa: BLE001
            self._embed_cache = None
        try:
            self._result_cache = QueryCache(cfg.cache_path, ttl_s=cfg.cache_ttl_s)
        except Exception:                              # noqa: BLE001
            self._result_cache = None

        # Retrievers — every one swappable.
        self._retrievers: list[Any] = [
            DenseRetriever(embedder, vector_store, embed_cache=self._embed_cache),
            BM25Retriever(bm25, vector_store, stopwords=cfg.bm25_stopwords),
        ]
        if symbol_index is not None:
            self._retrievers.append(SymbolRetriever(symbol_index))
        # Ripgrep is always available — silently no-ops if `rg` isn't installed.
        self._rg = RipgrepRetriever(repo_path)

        # print("self._result_cache: ", self._result_cache, ", self._embed_cache: ", self._embed_cache)

        self._head    = ""
        self._version = 0

    # ---------- properties for tests / introspection ----------

    @property
    def config(self) -> RagConfig:
        return self._cfg

    # ---------- public entry point ----------

    def search(
        self,
        query: str,
        k: int = 8,
        *,
        history: list[dict] | None = None,
        active_file: str | None = None,
        active_files: set[str] | None = None,
        return_meta: bool = False,
    ) -> list[Hit] | dict:
        """Run the full pipeline.

        Returns a ``list[Hit]`` by default (back-compat with
        ``list[RetrievedChunk]``); pass ``return_meta=True`` to receive
        the rich envelope `{results, context, queries_used, timings_ms,
        k}` from the plan.
        """
        if not query.strip() or k <= 0:
            return [] if not return_meta else {
                "results": [], "context": "", "queries_used": [],
                "timings_ms": {}, "k": 0,
            }

        active_files = set(active_files or ())
        if active_file:
            active_files.add(active_file)
        timings: dict[str, float] = {}

        # ``flags`` is part of the QueryCache key — bump it whenever a
        # tunable that changes the *shape* of results moves, so a stale
        # cache row from a prior config can never be reused.
        c = self._cfg
        flags = (
            f"r={int(bool(self._reranker))},m={int(bool(self._mmr))},"
            f"g={int(bool(self._graph))},c={int(c.use_crag)},"
            f"y={int(c.use_recency)},"
            f"kd={c.k_dense},ks={c.k_sparse},kr={c.k_rerank},kf={c.k_final},"
            f"ep={c.expand_pad},em={c.expand_max_lines},tb={c.token_budget},"
            f"ml={c.mmr_lambda}"
        )

        # 0. cache hit
        if self._result_cache is not None:
            cached = self._result_cache.get(
                query, head=self._head, version=self._version, flags=flags,
            )
            print("cache hit: ", cached)
            if cached is not None:
                hits = [Hit(**row) for row in cached][:k]
                if not return_meta:
                    return hits
                return {
                    "results": hits, "context": "",
                    "queries_used": [query], "timings_ms": {}, "k": len(hits),
                }

        # 1. rewrite — decompose/expand query via LLM (optional HyDE); pass-through if no LLM
        with self._timer("rewrite", timings):
            queries = self._rewriter.run(query, history, active_file)

        # 2. retrieve — fan-out Dense × BM25 × Symbol per query in parallel threads
        with self._timer("retrieve", timings):
            ranked_lists = self._retrieve_many(queries)

        # 3. fuse ranked lists by RRF; keep top k_rerank for the next stage. 
        # Dense + BM25 + Symbol retrievers run in parallel → N ranked lists.
        # RRF merges: score(hit) = Σ 1/(k+rank+1) across lists.
        with self._timer("fuse", timings):
            fused = self._fuser.run(ranked_lists)

        # 3a. zero-hit → ripgrep fallback (grep the repo as last resort)
        if not fused:
            with self._timer("rg_fallback", timings):
                fused = self._rg.run(query, max(k, self._cfg.k_rg))

        # 4. rerank — CrossEncoder re-scores top candidates by query relevance
        with self._timer("rerank", timings):
            top_for_rerank = fused[: self._cfg.k_rerank]
            reranked = (self._reranker.run(queries[0], top_for_rerank, top_n=self._cfg.k_rerank)
                        if self._reranker is not None else top_for_rerank)

        # 4a. CRAG: if reranked scores are too low, rewrite query and retry once
        if self._crag is not None and self._crag.needs_escalation(reranked):
            with self._timer("crag", timings):
                rq = self._crag.rewrite(queries[0], self._llm)
                if rq:
                    extra = self._fuser.run(self._retrieve_many([rq]))
                    pool  = self._merge_unique(reranked, extra)
                    reranked = (self._reranker.run(rq, pool[: self._cfg.k_rerank],
                                                   top_n=self._cfg.k_rerank)
                                if self._reranker is not None else pool)
                    queries.append(rq)

        # 5. boost — multiply scores by context signals (open files, exact match, freshness)
        boosted = RrfFuser.apply_boosts(
            reranked,
            active_files=active_files,
            half_life_days=self._cfg.half_life_days,
            active_file_boost=self._cfg.active_file_boost,
            symbol_exact_boost=self._cfg.symbol_exact_boost,
        )

        # 6. recency — boost recently-edited files via git log mtime
        if self._recency is not None:
            boosted = self._recency.run(boosted)

        # 7. MMR — remove near-duplicate chunks to diversify results
        if self._mmr is not None:
            with self._timer("mmr", timings):
                boosted = self._mmr.run(queries[0], boosted, k=max(k, self._cfg.k_final) * 2)

        # 8. graph expansion — pull exact definitions of symbols via SCIP/SymbolIndex
        if self._graph is not None:
            with self._timer("graph", timings):
                boosted = self._graph.run(boosted)

        # 9. adaptive-k — auto-pick k based on score distribution if caller passed k<=0
        if k <= 0:
            k = CrossEncoderReranker.adaptive_k(boosted, k_min=3, k_max=self._cfg.k_final)

        # 10. expand — pad surrounding lines + highlight query terms with ★ markers
        with self._timer("expand", timings):
            expanded = [
                ContextPacker.highlight(
                    ContextPacker.expand(
                        h, repo_root=self._repo,
                        pad=self._cfg.expand_pad,
                        max_lines=self._cfg.expand_max_lines
                    ),
                    queries[0],
                )
                for h in boosted[: max(k, self._cfg.k_final) * 2]
            ]

        # 11. pack — fit chunks into token_budget; drop lowest-ranked if over limit
        with self._timer("pack", timings):
            kept, ctx = self._packer.run(expanded)
        kept = kept[:k] if k else kept

        # 12. cache — store results so identical queries skip stages 1-11 next time
        if self._result_cache is not None:
            try:
                self._result_cache.put(
                    query,
                    [self._hit_to_dict(h) for h in kept],
                    head=self._head, version=self._version, flags=flags,
                )
            except Exception:                          # noqa: BLE001
                pass

        if not return_meta:
            return kept
        
        return {
            "results":      kept,
            "context":      ctx,
            "queries_used": queries,
            "timings_ms":   timings,
            "k":            len(kept),
        }

    # ---------- internals ----------

    def _retrieve_many(self, queries: list[str]) -> list[list[Hit]]:
        """Run every retriever × every query in parallel; flatten to lists."""
        jobs: list[tuple[Any, str, int]] = []
        ks = {
            "dense":  self._cfg.k_dense,
            "bm25":   self._cfg.k_sparse,
            "symbol": self._cfg.k_symbol,
        }
        for q in queries:
            for r in self._retrievers:
                jobs.append((r, q, ks.get(r.name, self._cfg.k_dense)))
        if not jobs:
            return []
        with ThreadPoolExecutor(max_workers=min(8, len(jobs))) as pool:
            return list(pool.map(lambda j: j[0].run(j[1], j[2]), jobs))

    @staticmethod
    def _merge_unique(a: list[Hit], b: list[Hit]) -> list[Hit]:
        seen = set()
        out: list[Hit] = []
        for src in (a, b):
            for h in src:
                if h.id in seen:
                    continue
                seen.add(h.id)
                out.append(h)
        return out

    @staticmethod
    def _hit_to_dict(h: Hit) -> dict:
        # Hit has slots-style fields; __dict__ works because no slots set.
        return dict(h.__dict__)
