"""index/bm25.py — `BM25Index` ABC."""
from __future__ import annotations

from abc import ABC, abstractmethod


class BM25Index(ABC):
    @abstractmethod
    def index(self, docs: list[tuple[str, str]]) -> None:
        """docs: list of (doc_id, text)."""

    @abstractmethod
    def search(self, query: str, k: int = 20) -> list[tuple[str, float]]: ...
