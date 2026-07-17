"""review/approval.py — `Approver` ABC."""
from __future__ import annotations

from abc import ABC, abstractmethod


class Approver(ABC):
    @abstractmethod
    def approve(self, diff_text: str, summary: str = "") -> bool: ...
