"""core/rag_pipeline.py — back-compat shim around :mod:`agent.core.rag`.

Older callers do::

    from agent.core.rag_pipeline import RagPipeline, RetrievedChunk

This module preserves that import path and the
``RagPipeline(embedder, vector_store, bm25, …) → list[RetrievedChunk]``
contract, while delegating every line of behaviour to the new
class-based pipeline in :mod:`agent.core.rag` (plan §2).

``RetrievedChunk`` is now an alias of :class:`agent.core.rag.Hit` —
the field surface is a strict superset (``id``, ``path``, ``span``,
``text``, ``score``, ``kind`` all match), so legacy attribute access
keeps working. New code should import :class:`Hit` directly.
"""
from __future__ import annotations

from agent.core.rag import RagConfig, RagPipeline
from agent.core.rag.types import Hit as RetrievedChunk

__all__ = ["RagPipeline", "RagConfig", "RetrievedChunk"]
