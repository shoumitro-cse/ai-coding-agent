"""index/embedder.py — `Embedder` ABC."""
from __future__ import annotations

from abc import ABC, abstractmethod


class Embedder(ABC):
    dimension: int = 0

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]: ...
