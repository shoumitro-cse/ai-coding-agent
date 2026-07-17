"""integrations/lsp/pool.py — `LspServerSpec` + `LspSessionPool` (plan §19).

Lazy per-language session pool sitting in front of :class:`LspClient`.

* :class:`LspServerSpec` — one extension's spawn command + init opts
* :class:`LspSessionPool` — facade that lazily spawns one :class:`LspClient`
  per file extension and routes ``definition()`` / ``references()`` /
  ``hover()`` calls through it.

Keeps the existing :class:`LspClient` ctor + behaviour intact; this
module is purely additive.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from agent.integrations.lsp.client import LspClient


# ---------------------------------------------------------------------------
# Server spec
# ---------------------------------------------------------------------------
@dataclass
class LspServerSpec:
    ext:          str
    command:      list[str]
    init_options: dict = field(default_factory=dict)
    timeout:      float = 15.0


DEFAULT_LSP_SERVERS: list[LspServerSpec] = [
    LspServerSpec(ext=".py",  command=["pyright-langserver", "--stdio"]),
    LspServerSpec(ext=".ts",  command=["typescript-language-server", "--stdio"]),
    LspServerSpec(ext=".tsx", command=["typescript-language-server", "--stdio"]),
    LspServerSpec(ext=".js",  command=["typescript-language-server", "--stdio"]),
    LspServerSpec(ext=".go",  command=["gopls"]),
    LspServerSpec(ext=".rs",  command=["rust-analyzer"]),
    LspServerSpec(ext=".c",   command=["clangd"]),
    LspServerSpec(ext=".cpp", command=["clangd"]),
]


# ---------------------------------------------------------------------------
# Pool / facade
# ---------------------------------------------------------------------------
class LspSessionPool:
    """Lazy per-extension :class:`LspClient` cache."""

    def __init__(
        self,
        workdir: str | Path = ".",
        specs: Iterable[LspServerSpec] | None = None,
        *,
        client_factory=None,
    ) -> None:
        self.workdir = Path(workdir)
        self._specs: dict[str, LspServerSpec] = {
            s.ext: s for s in (specs if specs is not None else DEFAULT_LSP_SERVERS)
        }
        self._sessions: dict[str, LspClient] = {}
        self._factory = client_factory or LspClient
        self._failed: set[str] = set()

    # ---- public API ----------------------------------------------------
    def session_for(self, file: str | Path) -> LspClient | None:
        ext = Path(file).suffix.lower()
        if ext in self._failed:
            return None
        if ext in self._sessions:
            return self._sessions[ext]
        spec = self._specs.get(ext)
        if spec is None:
            return None
        try:
            client = self._factory(
                spec.command,
                root_uri=f"file://{self.workdir.resolve()}",
                timeout=spec.timeout,
            )
        except Exception:
            self._failed.add(ext)
            return None
        self._sessions[ext] = client
        return client

    def definition(self, file: str, line: int, col: int) -> list[dict]:
        sess = self.session_for(file)
        if sess is None:
            return []
        try:
            return sess.definition(file, line, col)
        except Exception:
            return []

    def hover(self, file: str, line: int, col: int) -> dict:
        sess = self.session_for(file)
        if sess is None:
            return {}
        try:
            return sess.hover(file, line, col)
        except Exception:
            return {}

    def references(self, file: str, line: int, col: int) -> list[dict]:
        # Some servers expose references; fall back to definition when not.
        sess = self.session_for(file)
        if sess is None:
            return []
        if hasattr(sess, "references"):
            try:
                return sess.references(file, line, col)        # type: ignore[attr-defined]
            except Exception:
                return []
        return []

    def close(self) -> None:
        for c in list(self._sessions.values()):
            try: c.close()
            except Exception: pass
        self._sessions.clear()


__all__ = ["LspServerSpec", "LspSessionPool", "DEFAULT_LSP_SERVERS"]
