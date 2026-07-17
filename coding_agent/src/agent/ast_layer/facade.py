"""ast_layer/facade.py — `Parser`, `ParseCache`, `Hasher`."""
from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict
from pathlib import Path

from .adapters import AdapterRegistry
from .detect import LangDetector, ModulePath
from .types import ParseResult


class ParseCache:
    """Thread-safe bounded LRU keyed by ``(file, sha, lang)``."""

    def __init__(self, max_entries: int = 4096) -> None:
        self._max = int(max_entries)
        self._lock = threading.Lock()
        self._store: "OrderedDict[tuple, ParseResult]" = OrderedDict()

    def get(self, key: tuple) -> ParseResult | None:
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
                return self._store[key]
            return None

    def put(self, key: tuple, val: ParseResult) -> None:
        with self._lock:
            self._store[key] = val
            self._store.move_to_end(key)
            while len(self._store) > self._max:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()


class Hasher:
    """Content-hash helpers (Blake2b-160)."""

    @staticmethod
    def file_sha(data: bytes) -> str:
        return hashlib.blake2b(data, digest_size=20).hexdigest()


class Parser:
    """Cache-fronted multi-language parser dispatching to LanguageAdapters."""

    def __init__(
        self,
        cache: ParseCache | None = None,
        *,
        package_roots: tuple[str, ...] = ("src", "lib", "app"),
    ) -> None:
        self.cache = cache or ParseCache()
        self.package_roots = package_roots

    def parse(
        self,
        file: str,
        source: bytes,
        *,
        file_sha: str = "",
        package_roots: tuple[str, ...] | None = None,
    ) -> ParseResult:
        roots = package_roots or self.package_roots
        head = source[:128]
        lang = LangDetector.detect(Path(file), head) or "text"
        sha = file_sha or Hasher.file_sha(source)
        key = (file, sha, lang)

        cached = self.cache.get(key)
        if cached is not None:
            return cached

        mod_fqn = ModulePath.to_module(file, roots)
        syms: list = []
        errors: list[tuple[int, int]] = []

        adapter = AdapterRegistry.get(lang)
        if adapter is not None:
            syms, errors = adapter.parse(file, source, module_fqn=mod_fqn)

        res = ParseResult(
            file=file, lang=lang, symbols=syms, errors=errors,
            parsed_at_ns=time.time_ns(),
        )
        self.cache.put(key, res)
        return res

    @staticmethod
    def would_introduce_errors(lang: str, old_source: bytes, new_source: bytes) -> bool:
        adapter = AdapterRegistry.get(lang)
        if adapter is None:
            return False
        return adapter.would_introduce_errors(old_source, new_source)
