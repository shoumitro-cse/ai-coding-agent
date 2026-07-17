"""core/rag/rewriter.py — :class:`QueryRewriter` (plan §2.6, §2.7, §2.7.1).

Rewriting has three modes, layered:

1. **Condense** — multi-turn rewrite that resolves pronouns ("make
   *it* async") into a standalone search query.
2. **Decompose** — split a multi-hop question into 1–4 atomic sub-
   queries (off by default; expensive).
3. **HyDE** — for *vague* queries with no identifiers, hallucinate a
   tiny snippet whose embedding bridges the user-vocabulary /
   code-vocabulary gap.

Every step degrades gracefully when no LLM is available: the user's
original query passes through unchanged.
"""
from __future__ import annotations

from typing import Any, Callable

from .text import IdentifierExtractor


# ``llm`` is a callable: ``(prompt: str, *, max_tokens: int, temperature: float) -> str``.
LLMCallable = Callable[..., str]


class QueryRewriter:
    """One object, three composable rewrites.

    Parameters
    ----------
    llm:
        Any callable / object with ``.complete``. *None* disables
        every rewrite step (the original query passes through).
    use_hyde:
        Force HyDE on. When *None* (default), HyDE auto-engages only
        for queries with no identifiers (vague natural language).
    use_decompose:
        Split multi-hop questions into atomic sub-queries.

    How it works::

        run(query, history, active_file)
          │
          ├─ 1. condense — resolve pronouns ("make it async" → "make foo() async")
          │     uses chat history + active file; no-op if no LLM or no history
          │
          ├─ 2. decompose (off by default) — split into 1–4 atomic sub-queries
          │     "how does auth work and where is it tested?"
          │     → ["auth implementation", "auth test locations"]
          │
          └─ 3. HyDE (auto) — if query has no code identifiers, hallucinate a
                short snippet so the embedding matches code vocabulary
                "how do I save a record?" → appends imaginary snippet with .save()

        Returns list[str] of queries for the retrievers to fan out on.
        If no LLM is provided, every step is skipped — raw query passes through.
    """

    # ---------- prompts ----------

    CONDENSE_PROMPT = (
        "Rewrite the user's latest question as a standalone search query, "
        "resolving pronouns and \"it/that/this\" using the chat history "
        "and the file the user has open. Do not answer.\n\n"
        "Active file: {active}\n"
        "Chat history (most recent last):\n{history}\n\n"
        "Latest question: {q}\n\n"
        "Standalone query:"
    )

    HYDE_PROMPT = (
        "Write a short (≤8 lines) imaginary code snippet or docstring "
        "that would perfectly answer this question. Do not explain.\n\n"
        "Question: {q}\n\nImaginary snippet:"
    )

    DECOMPOSE_PROMPT = (
        "Split this question into 1–4 atomic search queries. "
        "Return one per line, no numbering.\n\nQuestion: {q}"
    )

    def __init__(
        self,
        llm: Any = None,
        *,
        use_hyde: bool | None = None,
        use_decompose: bool = False,
    ) -> None:
        self._llm = llm
        self._use_hyde = use_hyde
        self._use_decompose = use_decompose

    # ---------- public ----------

    def run(
        self,
        query: str,
        history: list[dict] | None = None,
        active_file: str | None = None,
    ) -> list[str]:
        """Return the list of queries the retrievers should run."""
        q = self.condense(query, list(history or []), active_file)
        queries = self.decompose(q) if self._use_decompose else [q]
        want_hyde = self._use_hyde
        if want_hyde is None:
            want_hyde = not IdentifierExtractor.has_any(q)
        if want_hyde and self._llm is not None:
            queries = [self.hyde(sub) for sub in queries]
        return queries

    # ---------- per-stage ----------

    def condense(self, query: str, history: list[dict],
                 active_file: str | None) -> str:
        """Resolve pronouns into a standalone query (§2.7.1)."""
        if not history and not active_file:
            return query
        if self._llm is None:
            return query
        h = "\n".join(
            f"{m.get('role','user')}: {str(m.get('content',''))[:240]}"
            for m in history[-6:]
        )
        out = self.call_llm(
            self._llm,
            self.CONDENSE_PROMPT.format(active=active_file or "-",
                                        history=h, q=query),
            max_tokens=120,
        ).strip()
        return out or query

    def hyde(self, query: str) -> str:
        """Append a hallucinated snippet — bridges vocabulary gap (§2.6)."""
        if self._llm is None:
            return query
        fake = self.call_llm(
            self._llm,
            self.HYDE_PROMPT.format(q=query),
            max_tokens=200,
            temperature=0.2,
        ).strip()
        return f"{query}\n\n{fake}" if fake else query

    def decompose(self, query: str) -> list[str]:
        """Split into 1–4 atomic queries (§2.7); always at least the original."""
        if self._llm is None:
            return [query]
        raw = self.call_llm(
            self._llm,
            self.DECOMPOSE_PROMPT.format(q=query),
            max_tokens=200,
        )
        qs = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        return qs[:4] or [query]

    # ---------- low-level LLM dispatch ----------

    @staticmethod
    def call_llm(llm: Any, prompt: str, *, max_tokens: int,
                 temperature: float = 0.0) -> str:
        """Best-effort dispatch over a few common LLM call shapes."""
        if llm is None:
            return ""
        try:
            if callable(llm):
                return llm(prompt, max_tokens=max_tokens,
                           temperature=temperature) or ""
            for meth in ("complete", "generate", "invoke"):
                fn = getattr(llm, meth, None)
                if callable(fn):
                    return fn(prompt, max_tokens=max_tokens,
                              temperature=temperature) or ""
        except Exception as e:                         # noqa: BLE001 - never break retrieval
            QueryRewriter._warn_once(e)
            return ""
        return ""

    # First LLM failure per process gets surfaced on stderr so the
    # operator notices that HyDE / decompose are silently no-ops; later
    # failures are still swallowed so a flaky LLM never breaks retrieval.
    _warned: bool = False

    @classmethod
    def _warn_once(cls, err: BaseException) -> None:
        if cls._warned:
            return
        cls._warned = True
        import sys
        sys.stderr.write(
            f"agent: QueryRewriter LLM failed — "
            f"{type(err).__name__}: {err}\n"
            f"agent: query rewriting disabled for this process; "
            f"retrieval falls back to the raw query.\n"
        )
