"""Unit tests for the RAG stack: NumpyCosineStore + AstChunker + Indexer + RagPipeline."""
from __future__ import annotations

from pathlib import Path

from agent.core.rag_pipeline import RagPipeline
from agent.index.bm25 import BM25Index
from agent.index.chunker import AstChunker
from agent.index.embedder import Embedder
from agent.index.reindex import Indexer
from agent.index.store_numpy import NumpyCosineStore
from agent.safety.ignore import IgnoreMatcher


# ---------- fakes ----------

class _HashEmbedder(Embedder):
    """Deterministic, stdlib-only embedder used in tests.

    Maps each lowercased token to a fixed bucket; vector[bucket] += 1. Two
    texts that share many tokens land near each other in cosine space.
    """
    dimension = 64

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for t in texts:
            v = [0.0] * self.dimension
            for tok in t.lower().split():
                v[hash(tok) % self.dimension] += 1.0
            out.append(v)
        return out


class _FakeBM25(BM25Index):
    """Tiny in-memory BM25 surrogate: token-overlap score."""
    def __init__(self) -> None:
        self._docs: list[tuple[str, set[str]]] = []

    def index(self, docs):
        self._docs = [(i, set(t.lower().split())) for i, t in docs]

    def search(self, query, k=20):
        q = set(query.lower().split())
        scored = [(i, float(len(q & toks))) for i, toks in self._docs if q & toks]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]


# ---------- NumpyCosineStore ----------

def test_numpy_store_add_search_persist_roundtrip(tmp_path: Path) -> None:
    s = NumpyCosineStore(tmp_path / "idx")
    s.add(["a", "b", "c"],
          [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]],
          [{"path": "a"}, {"path": "b"}, {"path": "c"}])
    hits = s.search([1.0, 0.0], k=2)
    assert [h[0] for h in hits] == ["a", "b"]
    assert hits[0][1] > hits[1][1] > 0.0
    s.persist()

    s2 = NumpyCosineStore(tmp_path / "idx")
    assert len(s2) == 3
    assert [h[0] for h in s2.search([1.0, 0.0], k=2)] == ["a", "b"]
    assert s2.get_meta("b") == {"path": "b"}


def test_numpy_store_handles_empty_search(tmp_path: Path) -> None:
    s = NumpyCosineStore(tmp_path / "idx")
    assert s.search([1.0, 0.0], k=5) == []


# ---------- AstChunker ----------

def test_ast_chunker_splits_python_by_top_level_def(tmp_path: Path) -> None:
    src = (
        '"""mod docstring"""\n'
        "import os\n"
        "\n"
        "def alpha(x):\n"
        "    return x + 1\n"
        "\n"
        "class Beta:\n"
        "    def m(self):\n"
        "        return 42\n"
    )
    chunks = AstChunker().chunk_file("m.py", src)
    kinds = [c.kind for c in chunks]
    assert "module" in kinds
    assert "function" in kinds
    assert "class" in kinds
    fn = next(c for c in chunks if c.kind == "function")
    assert "def alpha" in fn.text


def test_ast_chunker_falls_back_to_window_for_unknown_lang() -> None:
    src = "\n".join(f"line {i}" for i in range(1, 201))
    chunks = AstChunker(window_lines=80, overlap=10).chunk_file("x.txt", src)
    assert len(chunks) >= 2
    assert all(c.kind == "code" for c in chunks)
    # Spans must be 1-based and non-empty.
    assert chunks[0].span[0] == 1
    assert chunks[-1].span[1] == 200


def test_ast_chunker_handles_python_syntax_error_gracefully() -> None:
    chunks = AstChunker().chunk_file("bad.py", "def broken(:\n    pass\n")
    # Falls back to line-window — must not raise.
    assert chunks
    assert all(c.kind == "code" for c in chunks)


# ---------- Indexer + RagPipeline end-to-end ----------

def test_indexer_and_rag_pipeline_end_to_end(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "auth.py").write_text(
        '"""auth module"""\n'
        "def login(user, password):\n"
        "    return user == 'admin' and password == 'secret'\n"
    )
    (repo / "math_utils.py").write_text(
        "def add(a, b):\n"
        "    return a + b\n"
        "\n"
        "def multiply(a, b):\n"
        "    return a * b\n"
    )
    (repo / "ignored.log").write_text("noise\n")          # not in default exts

    store = NumpyCosineStore(tmp_path / "idx")
    bm25  = _FakeBM25()
    idx = Indexer(
        repo_root=repo,
        chunker=AstChunker(),
        embedder=_HashEmbedder(),
        store=store,
        bm25=bm25,
        ignore=IgnoreMatcher([]),
    )
    n = idx.reindex()
    assert n >= 3                                          # at least one chunk per real file

    pipe = RagPipeline(
        embedder=_HashEmbedder(),
        vector_store=store,
        bm25=bm25,
        candidate_k=20,
    )
    hits = pipe.search("login user password", k=3)
    assert hits, "RagPipeline returned no hits for an obvious query"
    paths = {h.path for h in hits}
    assert "auth.py" in paths, f"expected auth.py in top hits, got {paths}"
    top = hits[0]
    assert "login" in top.text
    assert top.span[0] >= 1


def test_indexer_respects_ignore_matcher(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "keep.py").write_text("def keep(): pass\n")
    (repo / "skip.py").write_text("def skip(): pass\n")

    store = NumpyCosineStore(tmp_path / "idx")
    idx = Indexer(
        repo_root=repo,
        chunker=AstChunker(),
        embedder=_HashEmbedder(),
        store=store,
        bm25=_FakeBM25(),
        ignore=IgnoreMatcher(["skip.py"]),
    )
    idx.reindex()
    # Scan every meta and assert skip.py is absent and keep.py is present.
    candidate_ids = [
        f"{name}:{a}-{b}"
        for name in ("keep.py", "skip.py")
        for a in range(1, 6) for b in range(1, 6)
    ]
    paths = {(store.get_meta(i) or {}).get("path") for i in candidate_ids}
    assert "skip.py" not in paths
    assert "keep.py" in paths
