"""core/rag/text.py — :class:`IdentifierExtractor` (shared symbol-name helper).

The other text helpers (``clean_for_bm25``, ``expand_chunk``,
``highlight_chunk``, ``ntoks``) now live as static methods on the
classes that own them — see :class:`BM25Retriever` and
:class:`ContextPacker`.
"""
from __future__ import annotations

import re


class IdentifierExtractor:
    """Pull likely code-identifier tokens out of a free-text query.

    Snake_case ≥ 4 chars OR CamelCase ≥ 3 chars — matches the kind of
    identifiers a code-intel question typically references.
    """

    _IDENT_RE = re.compile(r"[A-Z][A-Za-z0-9_]{2,}|[a-z_][a-z0-9_]{3,}")

    @classmethod
    def extract(cls, query: str) -> list[str]:
        """Return likely symbol candidates from ``query`` in original order."""
        return list(dict.fromkeys(cls._IDENT_RE.findall(query)))

    @classmethod
    def has_any(cls, query: str) -> bool:
        return cls._IDENT_RE.search(query) is not None
