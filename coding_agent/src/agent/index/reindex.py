"""index/reindex.py — `Indexer`.

Walks a repository, chunks each file via :class:`AstChunker`, embeds the
chunk texts via the configured :class:`Embedder`, and writes them to BOTH
the dense :class:`VectorStore` and the sparse :class:`BM25Index` so a
single ``reindex()`` keeps the two retrievers in sync.

`reindex(paths=None)` does a full rebuild from scratch (clears both stores
when the store supports `.reset()`); `reindex(paths=[...])` is intended
for incremental updates and currently rebuilds those paths' chunks (the
NumpyCosineStore tracks per-row metadata, so future per-path delete is a
small follow-up — out of scope for the walking skeleton).

Run-time state diagram (ASCII):

    Construction path — `Indexer(...)`:

            Indexer(repo_root, chunker, embedder, store, bm25, ignore,
                            extensions=None, max_file_bytes=512000, embed_batch=64)
                            |
                            v
            _root = Path(repo_root)
            _chunker/_emb/_store/_bm25/_ignore = injected collaborators
            _exts = extensions or _DEFAULT_EXTS
            _max_bytes = max_file_bytes
            _batch = max(1, embed_batch)

    Full rebuild path — `reindex(paths=None)`:

            reindex(paths)
                    |
                    v
            _collect(paths)
                    |
                    v
            _chunk_all(files)
                    |
                    v
            +-----------------------------+
            | any chunks?                 |
            +-------------+---------------+
                    no        | yes
                    |         v
                    |   ids   = path:start-end
                    |   texts = chunk.text
                    |   metas = {path, span, kind, text}
                    |         |
                    |         v
                    |   _reset_stores()
                    |         |
                    |         v
                    |   Dense path:
                    |     for each texts batch of _batch:
                    |       vecs = embedder.embed(texts[i:j])
                    |       store.add(ids[i:j], vecs, metas[i:j])
                    |         |
                    |         v
                    |   Sparse path:
                    |       bm25.index(list(zip(ids, texts)))
                    |         |
                    v         v
            _reset_stores()    _persist()
            _persist()              |
                    |                   v
                    v             return len(chunks)
            return 0

    Update path — `update(changed_paths)`:

            changed_paths empty? ──► return 0
                            |
                            v
            return reindex()   (currently full rebuild; per-path replace later)

    File collection path — `_collect(paths)`:

            paths provided?
                | yes -> candidates = [root / p for p in paths]
                | no  -> candidates = root.rglob("*")
                            |
                            v
            for each candidate:
                skip if not file
                skip if suffix not in _exts
                skip if outside repo_root
                skip if any path part in _SKIP_PARTS (.agent, .git, node_modules, ...)
                skip if .agentignore matches relative path
                skip if stat fails or file size > _max_bytes
                else keep Path
                            |
                            v
            return list[Path]

    Chunking path — `_chunk_all(files)`:

            for each file:
                read_text(utf-8)
                    | OSError / UnicodeDecodeError -> skip file
                    v
                rel = file path relative to repo root
                chunks.extend(chunker.chunk_file(rel, text))
                            |
                            v
            return list[Chunk]

    Store helpers:

            _reset_stores()
                -> if vector_store has callable reset(): reset()

            _persist()
                -> if vector_store has callable persist(): persist()
                     persistence exceptions are swallowed (best-effort)

Optional / default-constructed collaborators:

    Required constructor collaborators
        repo_root    Path            repository root to walk
        chunker      AstChunker      turns files into Chunk objects
        embedder     Embedder        embeds chunk text for dense retrieval
        store        VectorStore     dense index; must support add(); may
                                                                 optionally support reset()/persist()
        bm25         BM25Index       sparse lexical index; uses index(id,text)
        ignore       IgnoreMatcher   .agentignore matcher

    Optional constructor args
        extensions       set[str]|None = None   allowed suffixes; default is
                                                                                        _DEFAULT_EXTS
        max_file_bytes   int = 512000           skip very large files
        embed_batch      int = 64               dense embedding batch size;
                                                                                        clamped to at least 1

    Built internally
        _root       Path
        _exts       set[str]
        _max_bytes  int
        _batch      int

    Always skipped path parts
        .agent, .git, .hg, .svn, node_modules, __pycache__, .venv, venv,
        .tox, .mypy_cache, .pytest_cache, .ruff_cache, dist, build, .next,
        .nuxt, target

Chunk metadata written to VectorStore:
        id      "path:start-end"
        meta    {"path": str, "span": [start, end], "kind": str, "text": str}
"""
from __future__ import annotations

from pathlib import Path

from agent.index.bm25 import BM25Index
from agent.index.chunker import AstChunker, Chunk
from agent.index.embedder import Embedder
from agent.index.store import VectorStore
from agent.safety.ignore import IgnoreMatcher


class Indexer:
    _DEFAULT_EXTS = {
        ".py", ".pyi", ".js", ".jsx", ".ts", ".tsx", ".go", ".rs",
        ".java", ".kt", ".rb", ".php", ".cs", ".cpp", ".cc", ".c",
        ".h", ".hpp", ".swift", ".md", ".rst", ".toml", ".yaml",
        ".yml", ".json", ".sh", ".sql",
    }

    # Always-skip directory names. Critically includes ``.agent`` so the
    # agent's own state directory (prompt cache, telemetry, embed cache,
    # vector store, conversation memory) is never indexed back into RAG.
    _SKIP_PARTS = frozenset({
        ".agent", ".git", ".hg", ".svn", "node_modules", "__pycache__",
        ".venv", "venv", ".tox", ".mypy_cache", ".pytest_cache",
        ".ruff_cache", "dist", "build", ".next", ".nuxt", "target",
    })

    def __init__(
        self,
        repo_root: Path,
        chunker:   AstChunker,
        embedder:  Embedder,
        store:     VectorStore,
        bm25:      BM25Index,
        ignore:    IgnoreMatcher,
        extensions: set[str] | None = None,
        max_file_bytes: int = 512_000,
        embed_batch:    int = 64,
    ) -> None:
        self._root      = Path(repo_root)
        self._chunker   = chunker
        self._emb       = embedder
        self._store     = store
        self._bm25      = bm25
        self._ignore    = ignore
        self._exts      = set(extensions) if extensions is not None else set(self._DEFAULT_EXTS)
        self._max_bytes = max_file_bytes
        self._batch     = max(1, embed_batch)

    # ---------- public API ----------

    def reindex(self, paths: list[str] | None = None) -> int:
        """Rebuild the index. Returns the number of chunks indexed."""
        files = self._collect(paths)
        chunks = self._chunk_all(files)
        if not chunks:
            self._reset_stores()
            self._persist()
            return 0

        ids   = [self._chunk_id(c) for c in chunks]
        texts = [c.text for c in chunks]
        metas = [
            {"path": c.path, "span": list(c.span), "kind": c.kind, "text": c.text}
            for c in chunks
        ]

        self._reset_stores()
        # Dense: batched embed + add.
        for i in range(0, len(texts), self._batch):
            j = min(i + self._batch, len(texts))
            vecs = self._emb.embed(texts[i:j])
            self._store.add(ids[i:j], vecs, metas[i:j])
        # Sparse: index expects (id, text) pairs; built in one shot.
        self._bm25.index(list(zip(ids, texts)))
        self._persist()
        return len(chunks)

    def update(self, changed_paths: list[str]) -> int:
        """Refresh the index after a write. Currently a thin wrapper around
        :meth:`reindex` \u2014 sufficient for the walking skeleton; per-row
        delete-and-replace is a small follow-up. Returns total chunks."""
        if not changed_paths:
            return 0
        return self.reindex()

    # ---------- internals ----------

    def _collect(self, paths: list[str] | None) -> list[Path]:
        if paths:
            cand = [self._root / p for p in paths]
        else:
            cand = list(self._root.rglob("*"))
        out: list[Path] = []
        for p in cand:
            if not p.is_file():
                continue
            if p.suffix.lower() not in self._exts:
                continue
            try:
                rel = p.relative_to(self._root).as_posix()
            except ValueError:
                continue
            # Skip the agent's own state and other never-index dirs even
            # when no ``.agentignore`` is present.
            if any(part in self._SKIP_PARTS for part in p.relative_to(self._root).parts):
                continue
            if self._ignore.matches(rel):
                continue
            try:
                if p.stat().st_size > self._max_bytes:
                    continue
            except OSError:
                continue
            out.append(p)
        return out

    def _chunk_all(self, files: list[Path]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for f in files:
            try:
                text = f.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            rel = f.relative_to(self._root).as_posix()
            chunks.extend(self._chunker.chunk_file(rel, text))
        return chunks

    @staticmethod
    def _chunk_id(c: Chunk) -> str:
        return f"{c.path}:{c.span[0]}-{c.span[1]}"

    def _reset_stores(self) -> None:
        reset = getattr(self._store, "reset", None)
        if callable(reset):
            reset()

    def _persist(self) -> None:
        persist = getattr(self._store, "persist", None)
        if callable(persist):
            try:
                persist()
            except Exception:                       # noqa: BLE001 — persistence is best-effort
                pass
