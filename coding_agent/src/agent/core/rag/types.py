"""core/rag/types.py — :class:`Hit` and :class:`RagConfig` (plan §2 step 0).

Shared dataclasses for the RAG pipeline. ``Hit`` is the unified shape
every stage flows through; ``RagConfig`` holds the (frozen) tunables a
caller injects once at startup.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Hit:
    """A single retrieval result.

    Designed to be **shape-compatible** with the legacy
    ``RetrievedChunk`` so older code paths keep working — see
    :mod:`agent.core.rag_pipeline` for the re-export shim.
    """

    id:         str
    path:       str
    span:       tuple[int, int]              # (start_line, end_line) — 1-based
    text:       str = ""
    score:      float = 0.0
    kind:       str = "code"
    lang:       str = ""
    symbol:     str | None = None
    source:     str = ""                     # "dense" | "bm25" | "symbol" | "rg"
    rank:       int = 0
    rrf_score:    float = 0.0
    rerank_score: float = 0.0
    final_score:  float = 0.0
    mtime_ns:     int   = 0
    symbol_exact: bool  = False
    graph_pulled: bool  = False
    highlight:    str | None = None

    # ---------- legacy adapters ----------

    @property
    def start_line(self) -> int:
        return self.span[0] if self.span else 0

    @property
    def end_line(self) -> int:
        return self.span[1] if self.span else 0

    @property
    def content(self) -> str:                 # plan uses `content`, we use `text`
        return self.text


@dataclass
class RagConfig:
    """Tunables for :class:`RagPipeline`. All fields have safe defaults."""

    # candidate fan-out per retriever
    k_dense:    int = 30
    k_sparse:   int = 30
    k_symbol:   int = 20
    k_rg:       int = 30

    # downstream stages
    k_rerank:   int = 50                       # candidates fed to reranker
    k_final:    int = 8                        # adaptive ceiling

    rrf_k:        int   = 60                   # RRF constant
    mmr_lambda:   float = 0.5                  # MMR relevance/diversity trade-off
    rerank_model: str   = "BAAI/bge-reranker-v2-m3"

    # stage toggles
    use_rerank:  bool = True
    use_hyde:    bool = False                  # default off; auto-on for vague queries
    use_rewrite: bool = False
    use_mmr:     bool = True
    use_graph:   bool = True
    use_crag:    bool = True
    use_recency: bool = True

    # boosts
    half_life_days:        float = 14.0
    active_file_boost:     float = 1.5
    symbol_exact_boost:    float = 1.3
    recency_max_boost:     float = 0.20
    recency_half_life_days: float = 7.0

    # CRAG threshold
    crag_threshold: float = 0.30

    # context assembly
    token_budget: int = 6000
    expand_pad:   int = 32                     # ±lines of parent-context expansion
    expand_max_lines: int = 200

    # caches
    cache_path:     str = ".agent/qcache.sqlite"
    embed_cache_path: str = ".agent/qembed.sqlite"
    cache_ttl_s:    int = 3600

    # retriever ABCs
    bm25_stopwords: tuple[str, ...] = (
        "how", "do", "does", "i", "the", "a", "an", "is", "are",
        "what", "where", "when", "why", "can", "please", "show", "me",
    )
