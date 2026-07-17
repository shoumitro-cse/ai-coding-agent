"""index/types.py — shared dataclasses for plan §1.

`ChunkRecord` is the **on-disk contract** every downstream consumer
(§2 RAG, §3 AST, §4 patcher, §12 redaction, §20 persistence) reads.
`IndexConfig` is the single frozen object every indexer collaborator
takes — swap one field, get a different backend.

Per the OOP rule (no free helpers in the public namespace), the small
filesystem / hashing utilities live as ``@staticmethod``s on
:class:`ChunkRecord` (``hash_content``, ``make_id``, ``atomic_write``).
"""
from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

# ----- defaults referenced across §1 ------------------------------------

EMBED_BACKEND_DEFAULT = "local"
EMBED_MODEL_DEFAULT   = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_DIM_DEFAULT     = 384
EMBED_BATCH_DEFAULT   = 64
EMBED_WORKERS_DEFAULT = 1
INDEX_VERSION_DEFAULT = 4
MAX_FILE_BYTES        = 1_000_000
MAX_CHUNKS_FILE       = 200
EMBED_TOKEN_LIMIT     = 480           # leaves headroom under 512-cap models


# ----- dataclasses ------------------------------------------------------

@dataclass
class IndexConfig:
    """All tunables for the indexer + its collaborators (plan §1 Step 0)."""
    repo_path:      Path
    embed_backend:  str   = EMBED_BACKEND_DEFAULT
    embed_model:    str   = EMBED_MODEL_DEFAULT
    embed_dim:      int   = EMBED_DIM_DEFAULT
    embed_batch:    int   = EMBED_BATCH_DEFAULT
    embed_workers:  int   = EMBED_WORKERS_DEFAULT
    index_backend:  str   = "numpy"
    bm25_backend:   str   = "fastembed"
    index_version:  int   = INDEX_VERSION_DEFAULT
    max_usd:        float = 5.0
    cache_path:     Path  = field(default_factory=lambda: Path(".agent/embed-cache.db"))
    manifest_path:  Path  = field(default_factory=lambda: Path(".agent/manifest.json"))
    store_path:     Path  = field(default_factory=lambda: Path(".agent/index"))
    bm25_path:      Path  = field(default_factory=lambda: Path(".agent/bm25_fastembed.npz"))
    extensions:     set[str] | None = None
    max_file_bytes: int   = MAX_FILE_BYTES
    max_chunks_file: int  = MAX_CHUNKS_FILE


@dataclass
class ChunkRecord:
    """Plan §1 — Output record shape. The contract for §2 / §3 / §4."""
    id:            str
    path:          str
    chunk_id:      int
    symbol:        str | None
    kind:          str | None
    start_line:    int
    end_line:      int
    content:       str
    chunk_sha:     str
    lang:          str
    file_sha:      str
    mtime_ns:      int
    size:          int
    embed_model:   str
    embed_dim:     int
    index_version: int
    indexed_at:    float
    redacted:      list[str] | None = None
    vector:        list[float] | None = None

    def to_store(self) -> dict:
        return asdict(self)

    # ----- static helpers (replace the previous module-level free funcs) ---

    @staticmethod
    def hash_content(content: str | bytes) -> str:
        """blake2b-160 over UTF-8 bytes; fast and not deprecated."""
        if isinstance(content, str):
            content = content.encode("utf-8")
        return hashlib.blake2b(content, digest_size=20).hexdigest()

    @staticmethod
    def make_id(path: str, idx: int, sha: str) -> str:
        """Content-addressed: stable across runs, dedup-friendly."""
        return f"{sha[:12]}::{path}::{idx}"

    @staticmethod
    def atomic_write(path: Path, data: str) -> None:
        """Write to ``.tmp`` then ``os.replace`` — a crash leaves the old
        file intact (POSIX + NTFS atomic rename)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(data)
            os.replace(tmp, path)
        except Exception:                                # noqa: BLE001
            try: os.unlink(tmp)
            except OSError: pass
            raise


__all__ = [
    "EMBED_BACKEND_DEFAULT", "EMBED_MODEL_DEFAULT", "EMBED_DIM_DEFAULT",
    "EMBED_BATCH_DEFAULT", "EMBED_WORKERS_DEFAULT", "INDEX_VERSION_DEFAULT",
    "MAX_FILE_BYTES", "MAX_CHUNKS_FILE", "EMBED_TOKEN_LIMIT",
    "IndexConfig", "ChunkRecord",
]
