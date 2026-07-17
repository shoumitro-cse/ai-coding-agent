"""Tests for plan section 19 — LSP integration."""
from __future__ import annotations

from pathlib import Path

import pytest

from agent.integrations.lsp import (
    DEFAULT_LSP_SERVERS, LspClient, LspServerSpec, LspSessionPool,
)


# ----- helpers ------------------------------------------------------------
class _FakeClient:
    """Drop-in :class:`LspClient` replacement that records calls."""
    def __init__(self, command, *, root_uri=None, timeout=15.0,
                 hover_result=None, def_result=None, refs_result=None,
                 raise_on=None) -> None:
        self.command  = command
        self.root_uri = root_uri
        self.timeout  = timeout
        self._hover   = hover_result or {}
        self._def     = def_result if def_result is not None else []
        self._refs    = refs_result if refs_result is not None else []
        self._raise   = set(raise_on or [])
        self.closed   = False

    def hover(self, path, line, col):
        if "hover" in self._raise: raise RuntimeError("hover boom")
        return self._hover

    def definition(self, path, line, col):
        if "definition" in self._raise: raise RuntimeError("def boom")
        return self._def

    def references(self, path, line, col):
        if "references" in self._raise: raise RuntimeError("refs boom")
        return self._refs

    def close(self) -> None:
        self.closed = True


# ----- LspServerSpec ------------------------------------------------------
def test_server_spec_defaults() -> None:
    s = LspServerSpec(ext=".py", command=["pyright-langserver", "--stdio"])
    assert s.timeout == 15.0 and s.init_options == {}


def test_default_servers_include_python() -> None:
    exts = {s.ext for s in DEFAULT_LSP_SERVERS}
    assert ".py" in exts and ".ts" in exts and ".go" in exts


# ----- LspSessionPool -----------------------------------------------------
def test_pool_returns_none_for_unsupported_extension(tmp_path: Path) -> None:
    pool = LspSessionPool(tmp_path, specs=[], client_factory=_FakeClient)
    assert pool.session_for(tmp_path / "foo.py") is None


def test_pool_lazy_spawn_and_cache(tmp_path: Path) -> None:
    spawns: list = []
    def factory(cmd, **kw):
        c = _FakeClient(cmd, **kw)
        spawns.append(c)
        return c
    pool = LspSessionPool(
        tmp_path,
        specs=[LspServerSpec(ext=".py", command=["pyright"])],
        client_factory=factory,
    )
    s1 = pool.session_for("a.py")
    s2 = pool.session_for("b.py")
    assert s1 is s2
    assert len(spawns) == 1


def test_pool_separate_session_per_extension(tmp_path: Path) -> None:
    pool = LspSessionPool(
        tmp_path,
        specs=[
            LspServerSpec(ext=".py", command=["pyright"]),
            LspServerSpec(ext=".go", command=["gopls"]),
        ],
        client_factory=_FakeClient,
    )
    py = pool.session_for("x.py")
    go = pool.session_for("x.go")
    assert py is not None and go is not None and py is not go


def test_pool_failed_spawn_marks_extension(tmp_path: Path) -> None:
    def boom(*a, **k): raise FileNotFoundError("no binary")
    pool = LspSessionPool(
        tmp_path,
        specs=[LspServerSpec(ext=".py", command=["nope"])],
        client_factory=boom,
    )
    assert pool.session_for("x.py") is None
    # second call must NOT retry the broken spawn
    assert pool.session_for("y.py") is None


def test_pool_definition_routes_to_session(tmp_path: Path) -> None:
    fake = {"def_result": [{"uri": "file:///x", "range": {"start": {"line": 1, "character": 0}}}]}
    def factory(cmd, **kw): return _FakeClient(cmd, **kw, **fake)
    pool = LspSessionPool(
        tmp_path,
        specs=[LspServerSpec(ext=".py", command=["pyright"])],
        client_factory=factory,
    )
    out = pool.definition("a.py", 1, 0)
    assert out and out[0]["uri"] == "file:///x"


def test_pool_definition_swallows_session_error(tmp_path: Path) -> None:
    def factory(cmd, **kw): return _FakeClient(cmd, raise_on={"definition"}, **kw)
    pool = LspSessionPool(
        tmp_path,
        specs=[LspServerSpec(ext=".py", command=["pyright"])],
        client_factory=factory,
    )
    assert pool.definition("a.py", 1, 0) == []


def test_pool_hover_returns_empty_for_unsupported(tmp_path: Path) -> None:
    pool = LspSessionPool(tmp_path, specs=[], client_factory=_FakeClient)
    assert pool.hover("x.unknown", 0, 0) == {}


def test_pool_hover_returns_session_result(tmp_path: Path) -> None:
    def factory(cmd, **kw): return _FakeClient(cmd, hover_result={"contents": "x"}, **kw)
    pool = LspSessionPool(
        tmp_path,
        specs=[LspServerSpec(ext=".py", command=["pyright"])],
        client_factory=factory,
    )
    assert pool.hover("a.py", 0, 0) == {"contents": "x"}


def test_pool_references_falls_back_to_empty_when_session_lacks_method(tmp_path: Path) -> None:
    class _NoRefs:
        def __init__(self, *a, **k): self.closed = False
        def hover(self, *a, **k): return {}
        def definition(self, *a, **k): return []
        def close(self): self.closed = True
    pool = LspSessionPool(
        tmp_path,
        specs=[LspServerSpec(ext=".py", command=["pyright"])],
        client_factory=_NoRefs,
    )
    assert pool.references("a.py", 0, 0) == []


def test_pool_close_closes_all_sessions(tmp_path: Path) -> None:
    pool = LspSessionPool(
        tmp_path,
        specs=[
            LspServerSpec(ext=".py", command=["pyright"]),
            LspServerSpec(ext=".go", command=["gopls"]),
        ],
        client_factory=_FakeClient,
    )
    py = pool.session_for("x.py")
    go = pool.session_for("x.go")
    pool.close()
    assert py.closed and go.closed
