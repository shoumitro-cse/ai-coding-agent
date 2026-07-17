"""integrations/lsp/enrich.py — `LspEnricher` (plan §19).

Combines `LspClient` results into a chunk-metadata dict that the §1
indexer or §2 RAG pipeline can attach to a `ChunkRecord`.

The enrichment is best-effort: if the LSP server is unavailable we
return ``{}`` rather than failing the whole indexing pass.
"""
from __future__ import annotations

from agent.integrations.lsp.client import LspClient, LspUri


class LspEnricher:
    def __init__(self, client: LspClient) -> None:
        self._client = client

    def enrich_chunk(self, path: str, line: int, col: int = 0) -> dict:
        """Return ``{hover, signature, definitions}`` for ``(path, line, col)``.

        Any of the three keys may be missing if the LSP didn't return data;
        the dict is always JSON-serialisable.
        """
        meta: dict = {}
        try:
            hover = self._client.hover(path, line, col)
        except Exception:                                   # noqa: BLE001
            hover = {}
        text = self._hover_text(hover)
        if text:
            meta["hover"] = text
            sig = self._first_signature_line(text)
            if sig:
                meta["signature"] = sig

        try:
            defs = self._client.definition(path, line, col)
        except Exception:                                   # noqa: BLE001
            defs = []
        if defs:
            meta["definitions"] = [self._normalise_loc(d) for d in defs]
        return meta

    # ---------- helpers ----------

    @staticmethod
    def _hover_text(hover: dict) -> str:
        """LSP hover.contents may be a str, MarkedString, MarkedString[],
        or MarkupContent. Flatten to a single string."""
        if not hover:
            return ""
        contents = hover.get("contents")
        if contents is None:
            return ""
        if isinstance(contents, str):
            return contents.strip()
        if isinstance(contents, dict):
            return str(contents.get("value", "")).strip()
        if isinstance(contents, list):
            parts: list[str] = []
            for c in contents:
                if isinstance(c, str):
                    parts.append(c)
                elif isinstance(c, dict):
                    parts.append(str(c.get("value", "")))
            return "\n".join(p for p in parts if p).strip()
        return ""

    @staticmethod
    def _first_signature_line(text: str) -> str:
        for line in text.splitlines():
            s = line.strip()
            if not s or s.startswith("```"):
                continue
            return s
        return ""

    @staticmethod
    def _normalise_loc(loc: dict) -> dict:
        """Reduce a Location / LocationLink to ``{path, line, col}``."""
        uri = (loc.get("uri") or loc.get("targetUri") or "")
        rng = (loc.get("range") or loc.get("targetSelectionRange")
               or loc.get("targetRange") or {})
        start = rng.get("start") or {}
        return {
            "path": LspUri.uri_to_path(uri) if uri else "",
            "line": int(start.get("line", 0)),
            "col":  int(start.get("character", 0)),
        }
