"""budget/tokenizer.py — `Tokenizer` ABC + free heuristic + tiktoken (plan §10 step 1)."""
from __future__ import annotations

from abc import ABC, abstractmethod


class Tokenizer(ABC):
    @abstractmethod
    def count(self, text: str) -> int: ...


class HeuristicTokenizer(Tokenizer):
    """Default — free, zero-dep. ~4 chars per token."""

    def count(self, text: str) -> int:
        if not text:
            return 0
        return max(1, len(text) // 4)


class TiktokenTokenizer(Tokenizer):
    """Opt-in — exact for OpenAI / cl100k. Falls back to heuristic if
    ``tiktoken`` isn't installed so the agent never fails to boot."""

    def __init__(self, encoding: str = "cl100k_base") -> None:
        try:
            import tiktoken                          # type: ignore
            self._enc = tiktoken.get_encoding(encoding)
            self._fallback: HeuristicTokenizer | None = None
        except Exception:
            self._enc = None
            self._fallback = HeuristicTokenizer()

    def count(self, text: str) -> int:
        if self._enc is None:
            return self._fallback.count(text)        # type: ignore[union-attr]
        if not text:
            return 0
        return len(self._enc.encode(text))
