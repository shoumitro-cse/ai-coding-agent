"""core/rag/crag.py — :class:`CragGate` (plan §2.10.1).

Corrective RAG: after the first retrieval, look at the rerank score
of the top hit. If it's below ``threshold`` the search probably
missed the mark, so we ask the LLM for a tighter rewrite and run a
*single* corrective pass — never a recursive loop.
"""
from __future__ import annotations

from typing import Any

from .rewriter import QueryRewriter
from .types import Hit


_CRAG_REWRITE = (
    "The previous search did not find a relevant answer. "
    "Rewrite the query to be more specific (add likely identifiers, "
    "file-path hints, error strings). Return one line.\n\n"
    "Original: {q}\nNew query:"
)


class CragGate:
    """
    Decide whether the current top hit is good enough.

    Flow (called from pipeline stage 4a)::

        needs_escalation(hits)
          │  top_hit.rerank_score < threshold (default 0.30)?
          │
          ├─ no  → return False → pipeline continues normally
          │
          └─ yes → return True → pipeline calls rewrite(query, llm):
                     LLM rewrites query to be more specific
                     → one corrective retrieve + fuse + rerank pass
                     → never loops (single shot)

    Example: query "how does it work" scores 0.18 → CRAG fires,
    rewrites to "authentication middleware flow in auth.py" → re-retrieves.
    If no LLM is available, rewrite() returns None and the pipeline
    continues with the low-scoring results as-is.

    """

    def __init__(self, threshold: float = 0.30) -> None:
        self.threshold = threshold

    # ---------- decision ----------

    def needs_escalation(self, hits: list[Hit]) -> bool:
        if not hits:
            return True
        top = hits[0]
        score = top.rerank_score or top.final_score or top.rrf_score or top.score
        return score < self.threshold

    # ---------- corrective rewrite ----------

    def rewrite(self, query: str, llm: Any = None) -> str | None:
        if llm is None:
            return None
        out = QueryRewriter.call_llm(llm, _CRAG_REWRITE.format(q=query),
                                     max_tokens=80, temperature=0.0).strip()
        return out or None
