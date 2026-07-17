"""index/store.py — `VectorStore` ABC."""
from __future__ import annotations

from abc import ABC, abstractmethod


class VectorStore(ABC):
    @abstractmethod
    def add(self, ids: list[str], vectors: list[list[float]], metas: list[dict] | None = None) -> None: ...

    @abstractmethod
    def search(self, vector: list[float], k: int = 20) -> list[tuple[str, float]]: ...

    @abstractmethod
    def persist(self) -> None: ...
