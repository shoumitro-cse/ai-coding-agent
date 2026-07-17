"""agent.core.rag — class-based RAG-search pipeline (plan §2).

Public surface (every stage is a class — no free-function helpers):

* :class:`RagPipeline`           — orchestrator (plan §2 step 7)
* :class:`RagConfig`             — tunables
* :class:`Hit`                   — unified result record

Per-stage classes (importable for unit testing / swap-out):

* :class:`QueryRewriter`         — condense + HyDE + decompose
* :class:`Retriever` (Protocol)  — fan-out interface
* :class:`DenseRetriever`        — vector ANN
* :class:`BM25Retriever`         — sparse keyword (with ``.clean_query``)
* :class:`SymbolRetriever`       — exact-name lookup
* :class:`RipgrepRetriever`      — literal fallback
* :class:`RrfFuser`              — Reciprocal Rank Fusion + ``.apply_boosts``
* :class:`CrossEncoderReranker`  — bge-reranker-v2-m3 + ``.adaptive_k``
* :class:`MmrDiversifier`        — vector / path-level MMR
* :class:`GraphExpander`         — 1-hop SymbolIndex / SCIP defs
* :class:`RecencyBoost`          — git-mtime decay
* :class:`ContextPacker`         — token-budgeted assembly + ``.expand`` / ``.highlight``
* :class:`QueryCache`            — flag-keyed result cache
* :class:`QueryEmbedCache`       — query-embedding cache
* :class:`CragGate`              — low-confidence escalation
* :class:`IdentifierExtractor`   — shared symbol-name regex helper
"""
from __future__ import annotations

from .cache import QueryCache, QueryEmbedCache
from .crag import CragGate
from .fuse import RrfFuser
from .graph import GraphExpander
from .mmr import MmrDiversifier
from .pack import ContextPacker
from .pipeline import RagPipeline
from .recency import RecencyBoost
from .rerank import CrossEncoderReranker
from .retrievers import (
    BM25Retriever,
    DenseRetriever,
    Retriever,
    RipgrepRetriever,
    SymbolRetriever,
)
from .rewriter import QueryRewriter
from .text import IdentifierExtractor
from .types import Hit, RagConfig

__all__ = [
    # core
    "RagPipeline", "RagConfig", "Hit",
    # rewriter
    "QueryRewriter",
    # retrievers
    "Retriever", "DenseRetriever", "BM25Retriever",
    "SymbolRetriever", "RipgrepRetriever",
    # fuse / rerank / mmr
    "RrfFuser",
    "CrossEncoderReranker",
    "MmrDiversifier",
    # graph / recency
    "GraphExpander", "RecencyBoost",
    # pack / cache / crag
    "ContextPacker", "QueryCache", "QueryEmbedCache", "CragGate",
    # text
    "IdentifierExtractor",
]
