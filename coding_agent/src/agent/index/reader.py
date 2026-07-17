"""index/reader.py — `FileReader` (plan §1.2).

UTF-8 with a BOM + encoding fallback, so a Windows-saved CSV or a
Latin-1 README don't make the whole indexer skip a file. ``latin-1``
always succeeds (every byte is a valid code-point), so it's the
last-ditch fallback — the result may look weird, but the file gets
indexed.

Per the OOP rule (no free helpers in the public namespace), the
decode logic lives directly inside :meth:`FileReader.read`.
"""
from __future__ import annotations

import codecs
from pathlib import Path


class FileReader:
    """Stateless decoder. Swap for a smarter sniffer (e.g. ``chardet``)
    per-test by injecting a different :class:`FileReader` into
    :class:`CodeIndexer`."""

    def read(self, path: Path) -> str | None:
        """UTF-8 first, then BOM detection, then UTF-16 / latin-1.
        Returns ``None`` only when the file can't be read at all."""
        try:
            raw = path.read_bytes()
        except OSError:
            return None

        for bom, enc in (
            (codecs.BOM_UTF8,    "utf-8-sig"),
            (codecs.BOM_UTF16_LE, "utf-16"),
            (codecs.BOM_UTF16_BE, "utf-16"),
        ):
            if raw.startswith(bom):
                try:
                    return raw.decode(enc)
                except UnicodeDecodeError:
                    pass

        for enc in ("utf-8", "utf-16", "latin-1"):
            try:
                return raw.decode(enc)
            except UnicodeDecodeError:
                continue
        return None


__all__ = ["FileReader"]
