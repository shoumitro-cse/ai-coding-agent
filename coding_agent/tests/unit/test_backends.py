"""tests/unit/test_backends.py — tests for the 8 opt-in backends.

Covers `ChromaStore`, `FaissStore`, `QdrantStore`, `OpenAIEmbedder`,
`CohereEmbedder`, `McpClient`, `LspClient`, `LspEnricher`. Tests that
need a third-party SDK are skipped via :func:`pytest.importorskip` when
the SDK is missing, so the suite is green on a bare interpreter.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

# ---------- ChromaStore ----------------------------------------------------


def test_chroma_roundtrip(tmp_path: Path) -> None:
    pytest.importorskip("chromadb")
    from agent.index.store_chroma import ChromaStore

    cs = ChromaStore(str(tmp_path / "chr"), "agent")
    cs.add(
        ["a", "b", "c"],
        [[1.0, 0, 0], [0, 1.0, 0], [0.9, 0.1, 0]],
        [{"path": "x.py", "span": [1, 5]}, {"path": "y.py"}, {}],
    )
    assert len(cs) == 3
    hits = cs.search([1.0, 0, 0], k=2)
    assert hits[0][0] == "a"
    assert hits[0][1] >= hits[1][1]                           # ranking sane
    meta = cs.get_meta("a") or {}
    assert meta.get("path") == "x.py"


def test_chroma_flatten_meta_is_chroma_safe() -> None:
    from agent.index.store_chroma import ChromaStore
    _flatten_meta = ChromaStore._flatten_meta

    out = _flatten_meta({"path": "x.py", "span": (1, 5),
                          "tags": ["py", "src"], "weight": 0.5,
                          "garbage": None, "obj": object()})
    # only scalars allowed
    for v in out.values():
        assert isinstance(v, (str, int, float, bool))
    assert out["span_start"] == 1 and out["span_end"] == 5
    assert _flatten_meta({}) == {"_": ""}                     # no empty dicts


# ---------- FaissStore -----------------------------------------------------


def test_faiss_roundtrip_and_persist(tmp_path: Path) -> None:
    pytest.importorskip("faiss")
    pytest.importorskip("numpy")
    from agent.index.store_faiss import FaissStore

    d = str(tmp_path / "fa")
    fs = FaissStore(d, dim=3)
    fs.add(["a", "b", "c"],
           [[1.0, 0, 0], [0, 1.0, 0], [0.9, 0.1, 0]],
           [{"path": "x.py"}, {"path": "y.py"}, {"path": "z.py"}])
    assert len(fs) == 3
    hits = fs.search([1.0, 0, 0], k=2)
    assert hits[0][0] == "a" and hits[0][1] >= hits[1][1]
    fs.persist()

    fs2 = FaissStore(d, dim=3)
    assert len(fs2) == 3
    assert fs2.search([1.0, 0, 0], k=1)[0][0] == "a"
    assert (fs2.get_meta("a") or {}).get("path") == "x.py"


def test_faiss_dim_mismatch_raises(tmp_path: Path) -> None:
    pytest.importorskip("faiss")
    pytest.importorskip("numpy")
    from agent.index.store_faiss import FaissStore

    fs = FaissStore(str(tmp_path / "fa2"), dim=3)
    fs.add(["a"], [[1.0, 0, 0]])
    with pytest.raises(ValueError):
        fs.add(["b"], [[1.0, 0, 0, 0]])                       # wrong dim


def test_faiss_upsert_replaces(tmp_path: Path) -> None:
    pytest.importorskip("faiss")
    pytest.importorskip("numpy")
    from agent.index.store_faiss import FaissStore

    fs = FaissStore(str(tmp_path / "fa3"), dim=2)
    fs.add(["a", "b"], [[1.0, 0], [0, 1.0]],
           [{"v": 1}, {"v": 2}])
    fs.add(["a"], [[0, 1.0]], [{"v": 99}])                    # collision
    assert len(fs) == 2
    assert (fs.get_meta("a") or {}).get("v") == 99


# ---------- QdrantStore ----------------------------------------------------


def test_qdrant_roundtrip_in_memory() -> None:
    pytest.importorskip("qdrant_client")
    from agent.index.store_qdrant import QdrantStore

    qs = QdrantStore(":memory:", "agent_test", dim=3)
    qs.add(["a", "b", "c"],
           [[1.0, 0, 0], [0, 1.0, 0], [0.9, 0.1, 0]],
           [{"path": "x.py"}, {"path": "y.py"}, {"path": "z.py"}])
    assert len(qs) == 3
    hits = qs.search([1.0, 0, 0], k=2)
    assert hits and hits[0][0] == "a"
    assert (qs.get_meta("a") or {}).get("path") == "x.py"


# ---------- OpenAI / Cohere embedders --------------------------------------


def test_openai_embedder_dimensions_and_empty() -> None:
    from agent.index.embedder_openai import OpenAIEmbedder

    assert OpenAIEmbedder("k", "text-embedding-3-small").dimension == 1536
    assert OpenAIEmbedder("k", "text-embedding-3-large").dimension == 3072
    # Unknown models still get a sensible fallback dim.
    assert OpenAIEmbedder("k", "hypothetical-future-model").dimension == 1536
    # No SDK call for empty input.
    assert OpenAIEmbedder("k").embed([]) == []


def test_openai_embedder_missing_sdk(monkeypatch) -> None:
    """Force the lazy guard path even when `openai` is installed."""
    monkeypatch.setitem(sys.modules, "openai", None)
    from agent.index.embedder_openai import OpenAIEmbedder

    e = OpenAIEmbedder("k")
    with pytest.raises(RuntimeError, match="pip install openai"):
        e.embed(["hi"])


def test_openai_embedder_missing_key(monkeypatch) -> None:
    pytest.importorskip("openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    from agent.index.embedder_openai import OpenAIEmbedder

    with pytest.raises(RuntimeError, match="api_key"):
        OpenAIEmbedder(api_key=None).embed(["hi"])


def test_cohere_embedder_dimensions_and_empty() -> None:
    from agent.index.embedder_cohere import CohereEmbedder

    assert CohereEmbedder("k", "embed-english-v3.0").dimension == 1024
    assert CohereEmbedder("k", "embed-english-light-v3.0").dimension == 384
    assert CohereEmbedder("k").embed([]) == []


def test_cohere_embedder_missing_sdk(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "cohere", None)
    from agent.index.embedder_cohere import CohereEmbedder

    with pytest.raises(RuntimeError, match="pip install cohere"):
        CohereEmbedder("k").embed(["hi"])


# ---------- McpClient ------------------------------------------------------


_FAKE_MCP = (Path(__file__).resolve().parent.parent
             / "fixtures" / "fake_mcp_server.py")


@pytest.mark.skipif(not _FAKE_MCP.exists(), reason="fixture missing")
def test_mcp_client_list_and_call() -> None:
    from agent.integrations.mcp.client import McpClient

    client = McpClient([sys.executable, str(_FAKE_MCP)])
    try:
        tools = client.list_tools()
        names = {t["name"] for t in tools}
        assert {"echo", "boom"} <= names
        assert any("schema" in t for t in tools)

        out = client.call_tool("echo", {"msg": "hello"})
        assert out["text"] == "hello"
        assert out["isError"] is False

        with pytest.raises(RuntimeError, match="kaboom"):
            client.call_tool("boom", {})
    finally:
        client.close()


def test_local_mcp_server_list_and_call(tmp_path: Path) -> None:
    from agent.integrations.mcp.client import McpClient

    (tmp_path / "alpha.txt").write_text("hello")
    client = McpClient([sys.executable, "-m", "agent.integrations.mcp.local_server"], cwd=str(tmp_path))
    try:
        tools = client.list_tools()
        names = {t["name"] for t in tools}
        assert {"workspace_info", "list_dir"} <= names

        info = client.call_tool("workspace_info", {"path": "."})
        assert "alpha.txt" in info["text"]

        listing = client.call_tool("list_dir", {"path": "."})
        assert "alpha.txt" in listing["text"]
    finally:
        client.close()


@pytest.mark.skipif(not _FAKE_MCP.exists(), reason="fixture missing")
def test_mcp_client_dead_server() -> None:
    """A server that exits immediately must surface a clean RuntimeError."""
    from agent.integrations.mcp.client import McpClient

    false_bin = shutil.which("false") or "/usr/bin/false"
    client = McpClient([false_bin], timeout=2.0)
    with pytest.raises((RuntimeError, TimeoutError)):
        client.list_tools()
    client.close()


# ---------- LspClient + LspEnricher ----------------------------------------


_FAKE_LSP = (Path(__file__).resolve().parent.parent
             / "fixtures" / "fake_lsp_server.py")


@pytest.mark.skipif(not _FAKE_LSP.exists(), reason="fixture missing")
def test_lsp_client_hover_and_definition(tmp_path: Path) -> None:
    from agent.integrations.lsp.client import LspClient

    sample = tmp_path / "a.py"
    sample.write_text("def add(a, b):\n    return a + b\n")
    client = LspClient([sys.executable, str(_FAKE_LSP)],
                        root_uri=None, timeout=5.0)
    try:
        hov = client.hover(str(sample), 0, 4)
        assert "add" in (hov.get("contents") or {}).get("value", "")
        defs = client.definition(str(sample), 0, 4)
        assert defs and defs[0]["range"]["start"]["line"] == 4
    finally:
        client.close()


def test_lsp_enricher_helpers() -> None:
    from agent.integrations.lsp.enrich import LspEnricher

    _hover_text            = LspEnricher._hover_text
    _first_signature_line  = LspEnricher._first_signature_line
    _normalise_loc         = LspEnricher._normalise_loc

    # str / dict / list / None forms
    assert _hover_text(None) == "" == _hover_text({})
    assert _hover_text({"contents": "hi"}) == "hi"
    assert _hover_text({"contents": {"value": "hi"}}) == "hi"
    assert _hover_text({"contents": ["a", {"value": "b"}]}) == "a\nb"

    assert _first_signature_line("```py\ndef add(a,b)\nReturns.") == "def add(a,b)"

    loc = _normalise_loc({
        "uri": "file:///tmp/x.py",
        "range": {"start": {"line": 4, "character": 2},
                    "end": {"line": 4, "character": 8}},
    })
    assert loc["path"].endswith("x.py") and loc["line"] == 4 and loc["col"] == 2

    # LocationLink form
    link = _normalise_loc({
        "targetUri": "file:///tmp/y.py",
        "targetSelectionRange": {"start": {"line": 1, "character": 0},
                                   "end":   {"line": 1, "character": 1}},
    })
    assert link["path"].endswith("y.py") and link["line"] == 1


@pytest.mark.skipif(not _FAKE_LSP.exists(), reason="fixture missing")
def test_lsp_enricher_round_trip(tmp_path: Path) -> None:
    from agent.integrations.lsp.client import LspClient
    from agent.integrations.lsp.enrich import LspEnricher

    sample = tmp_path / "a.py"
    sample.write_text("def add(a, b):\n    return a + b\n")
    client = LspClient([sys.executable, str(_FAKE_LSP)], timeout=5.0)
    try:
        meta = LspEnricher(client).enrich_chunk(str(sample), 0, 4)
        assert "hover" in meta
        assert "definitions" in meta and meta["definitions"]
        assert meta["definitions"][0]["line"] == 4
    finally:
        client.close()


def test_lsp_enricher_swallows_errors() -> None:
    """Enricher must never raise if the underlying client fails."""
    from agent.integrations.lsp.enrich import LspEnricher

    class BoomClient:
        def hover(self, *a, **k): raise RuntimeError("nope")
        def definition(self, *a, **k): raise RuntimeError("nope")

    assert LspEnricher(BoomClient()).enrich_chunk("/x.py", 0, 0) == {}
