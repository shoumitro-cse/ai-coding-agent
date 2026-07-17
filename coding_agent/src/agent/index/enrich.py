"""index/enrich.py — `ChunkEnricher` (plan §1.3, §1.5.1).

* :meth:`ChunkEnricher.truncate_to_tokens` keeps every chunk under the
  embedder's context cap — the default `LocalEmbedder`
  (`all-MiniLM-L6-v2`) caps at 512 tokens; cloud models go up to ~8k.
  We deliberately avoid `tiktoken` (paid cl100k) for the default path;
  whitespace approximation is good enough for source code.
* :meth:`ChunkEnricher.enrich` prepends a tiny FILE / LANG / SYMBOL /
  LINES header before embedding so cosine similarity matches on
  filename and class name too. Single biggest free-recall win after
  BM25.

Per the OOP rule (no free helpers in the public namespace), both are
``@staticmethod``s so callers say ``ChunkEnricher.enrich(rec)``.
"""
from __future__ import annotations


class ChunkEnricher:
    """Token-cap + retrieval-header helpers for embedding inputs."""

    EMBED_TOKEN_LIMIT: int = 480           # default; matches §1.3 plan number

    @staticmethod
    def truncate_to_tokens(text: str, limit: int | None = None,
                           tokenizer=None) -> str:
        """Truncate using the embedder's own tokenizer when available.
        Falls back to a `~1 word == 1.3 tokens` heuristic — accurate
        enough for source code where identifiers tokenize 1:1."""
        if not text:
            return text
        cap = ChunkEnricher.EMBED_TOKEN_LIMIT if limit is None else limit
        if tokenizer is not None:
            try:
                ids = tokenizer.encode(text, add_special_tokens=False)
            except TypeError:
                ids = tokenizer.encode(text)
            if len(ids) <= cap:
                return text
            try:
                return tokenizer.decode(ids[:cap])
            except (TypeError, AttributeError):
                return text
        words = text.split()
        if len(words) * 1.3 <= cap:
            return text
        keep = max(1, int(cap / 1.3))
        return " ".join(words[:keep])

    @staticmethod
    def enrich(rec: dict) -> str:
        """Prepend a retrieval header to a record's content."""
        head = (
            f"FILE: {rec.get('path', '?')}\n"
            f"LANG: {rec.get('lang', '?')}\n"
            f"SYMBOL: {rec.get('symbol') or '-'}  ({rec.get('kind') or '-'})\n"
            f"LINES: {rec.get('start_line', '?')}-{rec.get('end_line', '?')}\n"
            "---\n"
        )
        return head + (rec.get("content") or "")


__all__ = ["ChunkEnricher"]
