"""index/code_indexer.py — `CodeIndexer` (plan §1 Step 9).

Top-level orchestrator that composes every collaborator from §1:
:class:`RepoWalker` → :class:`FileReader` → :class:`AstChunker` →
:class:`SecretRedactor` → :class:`EmbedCache` → :class:`Embedder` →
:class:`BM25Index` → :class:`VectorStore` → :class:`Manifest`. All
concrete backends are **dependency-injected** so a single ``__init__``
covers the entire free-default path, the OpenAI / Voyage / Cohere paid
path, and the Chroma / Faiss / Qdrant store paths.

Per the OOP rule (no free helpers in the public namespace), every
former module-level helper (``_sym_from_kind``, ``build_store``,
``build_bm25``, ``build_embedder``) is now a ``@staticmethod`` /
``@classmethod`` on :class:`CodeIndexer`. Use
:meth:`CodeIndexer.from_config` to get a fully-wired indexer with
default backends in one call.

The legacy :class:`agent.index.reindex.Indexer` is **untouched** — its
tests and call sites keep working. New call sites should prefer
:class:`CodeIndexer`.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Iterable

from agent.index.bm25 import BM25Index
from agent.index.chunker import AstChunker
from agent.index.compat import CompatibilityChecker
from agent.index.cost import CostGate
from agent.index.embed_cache import EmbedCache
from agent.index.embedder import Embedder
from agent.index.enrich import ChunkEnricher
from agent.index.manifest import Manifest
from agent.index.reader import FileReader
from agent.index.redactor import SecretRedactor
from agent.index.store import VectorStore
from agent.index.types import ChunkRecord, IndexConfig
from agent.index.walker import RepoWalker


ProgressCb = Callable[[int, int], None] | None


class CodeIndexer:
    """Compose once, call :meth:`build` (full) or :meth:`reindex`
    (incremental). Backends are injected — never instantiated inside.

    Use :meth:`from_config` for the one-line happy path that picks the
    default free / local backends per :class:`IndexConfig`.
    """

    def __init__(
        self, cfg: IndexConfig, store: VectorStore, bm25: BM25Index,
        embedder: Embedder, *,
        chunker:  AstChunker  | None = None,
        reader:   FileReader  | None = None,
        redactor: SecretRedactor | None = None,
        cache:    EmbedCache  | None = None,
        manifest: Manifest    | None = None,
    ) -> None:
        # Resolve once so RepoWalker's resolved paths match relative_to().
        cfg.repo_path = Path(cfg.repo_path).resolve()
        self.cfg      = cfg
        self.store    = store
        self.bm25     = bm25
        self.embedder = embedder
        self.walker   = RepoWalker(cfg.repo_path, max_file_bytes=cfg.max_file_bytes)
        self.reader   = reader   or FileReader()
        self.chunker  = chunker  or AstChunker()
        self.redactor = redactor or SecretRedactor()
        self.cache    = cache    or EmbedCache(str(cfg.cache_path))
        self.manifest = manifest or Manifest(cfg.manifest_path)

    # ---------- factory ----------

    @classmethod
    def from_config(cls, cfg: IndexConfig) -> "CodeIndexer":
        """One-shot wiring: builds default :class:`VectorStore` /
        :class:`BM25Index` / :class:`Embedder` per ``cfg.*_backend``."""
        return cls(
            cfg,
            store    = cls._build_store(cfg),
            bm25     = cls._build_bm25(cfg),
            embedder = cls._build_embedder(cfg),
        )

    # ---------- public ----------

    def build(self, *, on_progress: ProgressCb = None) -> list[ChunkRecord]:
        """Full rebuild. Resets store + BM25, re-embeds everything
        (modulo :class:`EmbedCache` hits)."""
        records = self._collect_records()
        CostGate.check([r.to_store() for r in records],
                       self.cfg.embed_model, max_usd=self.cfg.max_usd)
        self._embed(records, on_progress=on_progress)
        self._reset_store()
        self._upsert(records)
        self.bm25.index(self._bm25_pairs(records))
        self._persist()
        self._save_manifest()
        return records

    # alias matching the plan's class diagram
    run = build

    def update(self, changed_paths: list[str] | None = None) -> dict:
        """Convenience alias for the on-change callback wired in `cli.py`.
        Ignores ``changed_paths`` — :meth:`reindex` rediscovers them
        from the manifest diff, which is more accurate than the tool
        layer's `paths` (it doesn't catch out-of-band edits)."""
        return self.reindex()

    def reindex(self) -> dict:
        """Incremental update. Returns a small diagnostic dict."""
        old = self.manifest.load()
        meta = old.get("_meta", {})

        # version / model swap → full rebuild
        if (meta.get("index_version") not in (None, self.cfg.index_version) or
                meta.get("embed_model") not in (None, self.cfg.embed_model)):
            self.build()
            return {"changed": -1, "deleted": 0, "renamed": 0,
                    "skipped": "rebuild-version-swap"}

        # level 1: git fast-skip
        head = Manifest.git_head(self.cfg.repo_path)
        if head and meta.get("head") == head and Manifest.worktree_clean(self.cfg.repo_path):
            return {"changed": 0, "deleted": 0, "renamed": 0, "skipped": "git"}

        # level 2/3: mtime + sha diff
        new_state = Manifest.file_state_for(self.cfg.repo_path,
                                            (p for p, _ in self.walker))
        old_files = old.get("files", {})
        changed, deleted, renames = Manifest.diff_against(old_files, new_state)

        # purge deleted (and rename-old) paths from store
        purge = set(deleted) | {old_rel for old_rel, _ in renames}
        if purge:
            self._delete_paths(purge)

        # re-embed truly-changed files
        if changed:
            records = self._collect_records(only_paths=set(changed))
            CostGate.check([r.to_store() for r in records],
                           self.cfg.embed_model, max_usd=self.cfg.max_usd)
            self._embed(records)
            # delete old chunks for these paths first (chunk count may differ)
            self._delete_paths({r.path for r in records})
            self._upsert(records)
            # rebuild BM25 over the union — sparse postings can't be
            # diffed cheaply, and rebuild is fast on local backends.
            self._rebuild_bm25_from_store()

        self._persist()
        self.manifest.save(
            head=head, files=new_state,
            index_version=self.cfg.index_version,
            embed_model=self.cfg.embed_model,
        )
        return {"changed": len(changed), "deleted": len(deleted),
                "renamed": len(renames), "skipped": None}

    # ---------- safety / parity ----------

    def assert_compatible(self) -> None:
        CompatibilityChecker.assert_compatible(
            self.store,
            expected_model   = self.cfg.embed_model,
            expected_dim     = self.cfg.embed_dim,
            expected_version = self.cfg.index_version,
        )

    # ---------- internals ----------

    def _collect_records(self, only_paths: set[str] | None = None
                         ) -> list[ChunkRecord]:
        out: list[ChunkRecord] = []
        for path, lang in self.walker:
            rel = str(path.relative_to(self.cfg.repo_path))
            if only_paths is not None and rel not in only_paths:
                continue
            text = self.reader.read(path)
            if text is None:
                continue
            file_sha = ChunkRecord.hash_content(text)
            try:
                st = path.stat()
            except OSError:
                continue
            chunks = self.chunker.chunk(rel, text, lang,
                                        max_chunks=self.cfg.max_chunks_file)
            scrubbed = self.redactor.scrub([
                {"content": c.text, "start_line": c.span[0], "end_line": c.span[1],
                 "kind": c.kind, "symbol": self._sym_from_kind(c.kind)}
                for c in chunks
            ])
            for i, ch in enumerate(scrubbed):
                content = ChunkEnricher.truncate_to_tokens(ch["content"])
                out.append(ChunkRecord(
                    id            = ChunkRecord.make_id(rel, i, file_sha),
                    path          = rel,
                    chunk_id      = i,
                    symbol        = ch.get("symbol"),
                    kind          = ch.get("kind"),
                    start_line    = ch["start_line"],
                    end_line      = ch["end_line"],
                    content       = content,
                    chunk_sha     = ChunkRecord.hash_content(content),
                    lang          = lang,
                    file_sha      = file_sha,
                    mtime_ns      = st.st_mtime_ns,
                    size          = st.st_size,
                    embed_model   = self.cfg.embed_model,
                    embed_dim     = self.cfg.embed_dim,
                    index_version = self.cfg.index_version,
                    indexed_at    = time.time(),
                    redacted      = ch.get("redacted"),
                ))
        return out

    def _embed(self, records: list[ChunkRecord], *,
               on_progress: ProgressCb = None) -> None:
        """Batched embed with cache. Mutates ``records[i].vector``."""
        todo: list[ChunkRecord] = []
        for r in records:
            cached = self.cache.get(r.chunk_sha, self.cfg.embed_model)
            if cached is not None:
                r.vector = cached
            else:
                todo.append(r)

        batch = max(1, self.cfg.embed_batch)
        done_so_far = len(records) - len(todo)
        for i in range(0, len(todo), batch):
            chunk = todo[i:i + batch]
            texts = [ChunkEnricher.enrich(r.to_store()) for r in chunk]
            vecs  = self.embedder.embed(texts)
            for r, v in zip(chunk, vecs):
                vec = list(v)
                r.vector = vec
                self.cache.put(r.chunk_sha, self.cfg.embed_model, vec)
            done_so_far += len(chunk)
            if on_progress is not None:
                on_progress(done_so_far, len(records))

    def _bm25_pairs(self, records: list[ChunkRecord]
                    ) -> list[tuple[str, str]]:
        return [(r.id, r.content) for r in records]

    def _upsert(self, records: list[ChunkRecord], batch: int = 500) -> None:
        for i in range(0, len(records), batch):
            chunk = records[i:i + batch]
            ids   = [r.id for r in chunk]
            vecs  = [r.vector or [] for r in chunk]
            metas = [{
                "path": r.path, "span": [r.start_line, r.end_line],
                "kind": r.kind, "text": r.content, "lang": r.lang,
                "symbol": r.symbol, "file_sha": r.file_sha,
                "embed_model": r.embed_model, "embed_dim": r.embed_dim,
                "index_version": r.index_version,
                "mtime_ns": r.mtime_ns, "indexed_at": r.indexed_at,
            } for r in chunk]
            self.store.add(ids, vecs, metas)

    def _reset_store(self) -> None:
        for obj in (self.store, self.bm25):
            reset = getattr(obj, "reset", None)
            if callable(reset):
                try: reset()
                except Exception:                                # noqa: BLE001
                    pass

    def _persist(self) -> None:
        for obj, method in ((self.store, "persist"), (self.bm25, "save")):
            fn = getattr(obj, method, None)
            if callable(fn):
                try: fn()
                except Exception:                                # noqa: BLE001
                    pass

    def _delete_paths(self, paths: Iterable[str]) -> None:
        """Best-effort per-path delete; falls back to a full reset when
        the underlying store doesn't expose enough surface."""
        # 1) preferred: store exposes .delete + path lookup
        delete = getattr(self.store, "delete", None)
        get_by_paths = getattr(self.store, "get_by_paths", None)
        if callable(delete) and callable(get_by_paths):
            metas = get_by_paths(set(paths))
            ids   = [m["id"] for m in metas if "id" in m]
            if ids:
                try: delete(ids)
                except Exception:                                # noqa: BLE001
                    pass
            return
        # 2) fallback: scan internal lists (NumpyCosineStore exposes _ids/_metas)
        ids_attr = getattr(self.store, "_ids", None)
        metas_attr = getattr(self.store, "_metas", None)
        delete = getattr(self.store, "delete", None)
        if (callable(delete) and isinstance(ids_attr, list)
                and isinstance(metas_attr, list)):
            ps = set(paths)
            ids = [i for i, m in zip(ids_attr, metas_attr)
                   if (m or {}).get("path") in ps]
            if ids:
                try: delete(ids)
                except Exception:                                # noqa: BLE001
                    pass

    def _rebuild_bm25_from_store(self) -> None:
        """Reindex BM25 from the current dense store contents — fast on
        local backends, no extra fields to keep in sync."""
        ids_attr = getattr(self.store, "_ids", None)
        metas_attr = getattr(self.store, "_metas", None)
        if not (isinstance(ids_attr, list) and isinstance(metas_attr, list)):
            return
        pairs = [(i, (m or {}).get("text") or "")
                 for i, m in zip(ids_attr, metas_attr)]
        try:
            self.bm25.index(pairs)
        except Exception:                                        # noqa: BLE001
            pass

    def _save_manifest(self) -> None:
        head = Manifest.git_head(self.cfg.repo_path)
        files = Manifest.file_state_for(self.cfg.repo_path,
                                         (p for p, _ in self.walker))
        self.manifest.save(
            head=head, files=files,
            index_version=self.cfg.index_version,
            embed_model=self.cfg.embed_model,
        )

    # ---------- static helpers (replace former module-level free funcs) -----

    @staticmethod
    def _sym_from_kind(kind: str | None) -> str | None:
        """Best-effort: extract a 'symbol' label out of the chunk's kind
        field for chunks that don't already carry one (markdown headings,
        notebook cells)."""
        if not kind:
            return None
        if ":" in kind:
            return kind.split(":", 1)[1] or None
        return None

    @staticmethod
    def _build_store(cfg: IndexConfig,
                     persist_dir: Path | None = None) -> VectorStore:
        """Default = NumpyCosineStore; switches via ``cfg.index_backend``."""
        pdir = persist_dir or cfg.store_path
        if cfg.index_backend == "chroma":
            from agent.index.store_chroma import ChromaStore
            return ChromaStore(str(pdir))                            # type: ignore[arg-type]
        if cfg.index_backend == "faiss":
            from agent.index.store_faiss import FaissStore
            return FaissStore(str(pdir))                             # type: ignore[arg-type]
        if cfg.index_backend == "qdrant":
            from agent.index.store_qdrant import QdrantStore
            return QdrantStore(str(pdir))                            # type: ignore[arg-type]
        from agent.index.store_numpy import NumpyCosineStore
        return NumpyCosineStore(pdir)

    @staticmethod
    def _build_bm25(cfg: IndexConfig) -> BM25Index:
        """Default = FastembedBM25Index; ``rank_bm25`` is the fallback."""
        if cfg.bm25_backend == "rank_bm25":
            from agent.index.bm25_rank import RankBM25Index
            return RankBM25Index()
        from agent.index.bm25_fastembed import FastembedBM25Index
        return FastembedBM25Index()

    @staticmethod
    def _build_embedder(cfg: IndexConfig) -> Embedder:
        """Default = LocalEmbedder; OpenAI / Cohere are opt-in."""
        if cfg.embed_backend == "openai":
            from agent.index.embedder_openai import OpenAIEmbedder
            return OpenAIEmbedder(model=cfg.embed_model)             # type: ignore[call-arg]
        if cfg.embed_backend == "cohere":
            from agent.index.embedder_cohere import CohereEmbedder
            return CohereEmbedder(model=cfg.embed_model)             # type: ignore[call-arg]
        from agent.index.embedder_local import LocalEmbedder
        try:
            return LocalEmbedder(model=cfg.embed_model)              # type: ignore[call-arg]
        except TypeError:
            return LocalEmbedder()


__all__ = ["CodeIndexer"]
