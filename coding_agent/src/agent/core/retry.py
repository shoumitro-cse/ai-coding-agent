"""core/retry.py — `Retry` policy helper. Skeleton."""
from __future__ import annotations

import time


class Retry:
    def __init__(self, attempts: int = 3, base: float = 0.25) -> None:
        self._attempts = attempts; self._base = base

    def call(self, fn, *args, **kwargs):
        last = None
        for i in range(self._attempts):
            try:
                return fn(*args, **kwargs)
            except Exception as e:
                last = e
                time.sleep(self._base * (2 ** i))
        raise last  # type: ignore[misc]
