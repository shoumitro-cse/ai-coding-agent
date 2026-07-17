"""index/redactor.py — `SecretRedactor` (plan §1.4).

A path-level filter (§12.1) is necessary but not sufficient — keys leak
into normal source files (config defaults, test fixtures, comments).
Run :meth:`scrub` on every chunk **before** it ever reaches the
embedding API.

Wraps the existing :class:`agent.llm.redact.Redactor` so the regex set
lives in exactly one place. Per the OOP rule, every former free helper
(``redact``, ``safe_chunk``, ``_hits``) is a method on
:class:`SecretRedactor`.
"""
from __future__ import annotations

import re
from typing import Iterable

from agent.llm.redact import Redactor, _DEFAULT_PATTERNS


class SecretRedactor:
    """Per-chunk secret scrubber used by :class:`CodeIndexer`."""

    def __init__(self, redactor: Redactor | None = None) -> None:
        self._r = redactor or Redactor()

    # ----- public API -------------------------------------------------

    def scrub(self, chunks: Iterable[dict]) -> list[dict]:
        return [self.scrub_chunk(c) for c in chunks]

    def scrub_chunk(self, c: dict) -> dict:
        """Mutating helper — replaces ``c['content']`` with the redacted
        text and stamps ``c['redacted']`` when any pattern fired."""
        text, hits = self.scrub_text(c.get("content", "") or "")
        c["content"] = text
        if hits:
            c["redacted"] = hits
        return c

    def scrub_text(self, text: str) -> tuple[str, list[str]]:
        """Return ``(scrubbed_text, list_of_pattern_names_that_matched)``."""
        hits = self._hits(text,
                          list(getattr(self._r, "_patterns", _DEFAULT_PATTERNS)))
        return self._r.redact(text), hits

    # ----- internals (static) ----------------------------------------

    @staticmethod
    def _hits(text: str, patterns: list[re.Pattern]) -> list[str]:
        out: list[str] = []
        for p in patterns:
            if p.search(text):
                out.append(p.pattern[:40])
        return out


__all__ = ["SecretRedactor"]
