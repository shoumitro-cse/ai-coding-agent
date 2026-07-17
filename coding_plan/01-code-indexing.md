# 1. Code indexing

> **Class contract** (see [README → OOP requirements](README.md#oop-requirements))
>
> | File | Class | Notes |
> |---|---|---|
> | `index/types.py`        | `IndexConfig`, `ChunkRecord` | dataclasses; `ChunkRecord` also owns `@staticmethod` `hash_content` / `make_id` / `atomic_write` (the only filesystem / hashing primitives indexer code uses) |
> | `index/walker.py`       | `RepoWalker` | filesystem traversal + filtering; static class members own every former free helper (`is_generated`, `language_for`, `is_binary`, `load_specs`, `should_index`, `walk_repo`) plus the constants (`IGNORE_DIRS`, `LANG_BY_EXT`, `EXTENSIONLESS`, `GENERATED_GLOBS`) |
> | `index/reader.py`       | `FileReader` | `.read(path)` — UTF-8 → BOM sniff → UTF-16 → latin-1 fallback; no module-level helpers |
> | `index/chunker.py`      | `AstChunker`, `Chunk` | tree-sitter / `ast` splitter; statics own markdown / notebook / per-file-cap / language-dispatch (`.chunk_markdown` / `.chunk_notebook` / `.cap_chunks` / `.chunk(path, source, lang)`) |
> | `index/redactor.py`     | `SecretRedactor` | `.scrub(chunks)` / `.scrub_chunk` / `.scrub_text` / `_hits` static |
> | `index/enrich.py`       | `ChunkEnricher` | static `truncate_to_tokens(text, limit, tokenizer)` + static `enrich(rec)`; class constant `EMBED_TOKEN_LIMIT` |
> | `index/cost.py`         | `CostGate`, `CostGateError` | classmethod `estimate(records, model)` + classmethod `check(records, model, max_usd)`; class dict `EMBED_PRICE_PER_1M`; static `_ntoks` |
> | `index/compat.py`       | `CompatibilityChecker`, `IndexCompatibilityError` | static `assert_compatible(store, *, expected_model, expected_dim, expected_version)` |
> | `index/embed_cache.py`  | `EmbedCache` | sha → vec sqlite (WAL) |
> | `index/embedder.py`     | `Embedder` (ABC) | `.embed(texts) -> list[list[float]]` |
> | `index/embedder_local.py`  | **`LocalEmbedder(Embedder)`** | **default — free, no key, no network**; runs `fastembed` ONNX runtime (default model `sentence-transformers/all-MiniLM-L6-v2`, 384 dim — same `fastembed` dep already used by `FastembedBM25Index`); `sentence-transformers` is an opt-in fallback for models fastembed doesn't ship |
> | `index/embedder_openai.py` | `OpenAIEmbedder(Embedder)` | opt-in via `[embedding] backend = "openai"`; static `_batches(seq, n)` |
> | `index/embedder_cohere.py` | `CohereEmbedder(Embedder)` | opt-in; static `_batches(seq, n)` |
> | `index/store.py`        | `VectorStore` (ABC) | `.add(ids, vectors, meta)`, `.query(vec, top_k) -> list[Hit]` |
> | `index/store_numpy.py`  | **`NumpyCosineStore(VectorStore)`** | **default — custom cosine-similarity model**: L2-normalised `numpy.ndarray` + one matmul per query, persisted to `.agent/index/vectors.npz` + `meta.jsonl`. No external DB, no network. |
> | `index/store_chroma.py` | `ChromaStore(VectorStore)` | opt-in via `[index] backend = "chroma"`; static `_flatten_meta(m)` |
> | `index/store_faiss.py`  | `FaissStore(VectorStore)` | opt-in |
> | `index/store_qdrant.py` | `QdrantStore(VectorStore)` | opt-in; static `_qid(s)` |
> | `index/bm25.py`         | `BM25Index` (ABC) | `.build(records)`, `.query(tokens, k) -> list[(doc_idx, score)]`, `.save()` / `.load()` |
> | `index/bm25_fastembed.py` | **`FastembedBM25Index(BM25Index)`** | **default — free**: `fastembed.SparseTextEmbedding("Qdrant/bm25")`; per-doc sparse vector (token-hash indices + IDF values), scored client-side by sparse dot product |
> | `index/bm25_rank.py`    | `RankBM25Index(BM25Index)` | zero-extra-dep fallback via `rank_bm25` (pure-Python `BM25Okapi`) |
> | `index/manifest.py`     | `Manifest` | `.load()` / `.save(...)` plus classmethods `git_head` / `worktree_clean` and static `_git` / `file_state_for` / `diff_against` |
> | `index/scip.py`         | `ScipGraph` | `.goto_definition(file, line, col)` / `.find_references(symbol)` / `.reload()`; static `_load(path)` |
> | `index/watcher.py`      | `IndexWatcher` | `watchdog` debounce; classmethod `start(repo, indexer, *, debounce_s)` |
> | `index/code_indexer.py` | `CodeIndexer` | orchestrator: walker → reader → chunker → redactor → cache → embedder → bm25 → store → manifest. `from_config(cfg)` classmethod wires defaults in one call; statics `_build_store` / `_build_bm25` / `_build_embedder` / `_sym_from_kind` |
> | `index/reindex.py`      | `Indexer` | legacy entry point retained for back-compat with §2 RAG smoke tests |
>
> **There are zero free helper functions** in the `agent.index`
> public namespace — every behaviour ships as a method on the class
> above. Tests import the class directly.

Code indexing scans the repo and produces searchable, embedded chunks
plus a sparse keyword index. Done well, it's the foundation everything
else stands on; done poorly, every downstream component (RAG, AST,
patcher) inherits the rot.

> Related: [2. RAG search](02-rag-search.md), [3. AST parsing](03-ast-parsing.md), [4. Patch editing](04-patch-editing.md), [12. Secret redaction](12-secret-redaction.md), [20. Persistence](20-persistence.md), [23. Configuration](23-config.md)

```text
Repo folder
  ↓
Git fast-skip? (HEAD unchanged + clean worktree) → done
  ↓
Walk (no symlink loops, honor .gitignore + .agentignore + generated-file filter)
  ↓
Filter (size, binary, secret, language, lockfile)
  ↓
Read with encoding detection (incl. .ipynb cell extraction)
  ↓
Chunk (symbol-aware via AST, markdown-by-heading, line-fallback, token-capped)
  ↓
Pre-redact secrets (12) inside chunk text
  ↓
Enrich each chunk: prepend "FILE/SYMBOL/LANG" header for retrieval
  ↓
Dedup by chunk-content hash (license headers embedded once)
  ↓
Cost guard: abort if projected spend > threshold
  ↓
Embed in batches (resumable checkpoints) using LocalEmbedder (default,
  free, on-CPU `fastembed` ONNX — same runtime as BM25, no PyTorch dep)
  + build BM25 sparse
  index (default `FastembedBM25Index` via `fastembed` +
  `Qdrant/bm25` — free; `RankBM25Index` is the zero-extra-dep fallback)
  ↓
Store in NumpyCosineStore (default, free, in-process cosine similarity
  via NumPy matmul; persists to .agent/index/vectors.npz + meta.jsonl)
  with rich metadata + index version stamp
  ↓
Optionally emit SCIP code-graph for cross-references
  ↓
Atomic-write manifest (path, mtime_ns, sha, n_chunks, HEAD sha)
  ↓
Optional file watcher → live re-index on save
```

## 1.1 Decide what to index

Six layers of filtering, in order. The earliest layer that rejects
wins (cheapest checks first).

```python
from pathlib import Path
import os, fnmatch

# Layer 1: directory blacklist (cheap)
IGNORE_DIRS = {
    ".git", "node_modules", "__pycache__", ".venv", "venv", "env",
    "dist", "build", "out", ".next", ".nuxt", ".cache", "target",
    ".idea", ".vscode", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    "coverage", ".coverage", "htmlcov",
}

# Layer 2: language → extension map
LANG_BY_EXT = {
    ".py": "python",   ".pyi": "python",
    ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".ts": "typescript", ".tsx": "typescript", ".jsx": "javascript",
    ".java": "java", ".kt": "kotlin", ".scala": "scala",
    ".go": "go", ".rs": "rust", ".rb": "ruby", ".php": "php",
    ".c": "c", ".h": "c", ".cpp": "cpp", ".hpp": "cpp", ".cc": "cpp",
    ".cs": "csharp", ".swift": "swift", ".m": "objc", ".mm": "objc",
    ".sh": "shell", ".bash": "shell", ".zsh": "shell",
    ".sql": "sql",
    ".md": "markdown", ".mdx": "markdown",
    ".json": "json", ".yaml": "yaml", ".yml": "yaml", ".toml": "toml",
    ".html": "html", ".css": "css", ".scss": "scss",
    ".tf": "terraform", ".dockerfile": "dockerfile",
}
EXTENSIONLESS = {                      # filename → language
    "Dockerfile": "dockerfile",
    "Makefile": "make",
    "Justfile": "just",
    "Rakefile": "ruby",
}

MAX_FILE_BYTES   = 1_000_000          # 1 MB
MAX_CHUNKS_FILE  = 200                # cap per file (kills minified bombs)

# Layer 3: generated / vendored / lockfile patterns (cheap glob match)
GENERATED_GLOBS = {
    "*.min.js", "*.min.css", "*.bundle.js", "*.map",
    "*_pb2.py", "*_pb2_grpc.py", "*.pb.go", "*.pb.cc", "*.pb.h",
    "*.generated.*", "*.gen.go", "*_generated.go",
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml",
    "poetry.lock", "Pipfile.lock", "uv.lock",
    "Cargo.lock", "go.sum", "composer.lock", "Gemfile.lock",
}

def is_generated(path: Path) -> bool:
    name = path.name
    if any(fnmatch.fnmatch(name, g) for g in GENERATED_GLOBS):
        return True
    # auto-detect: check first 5 lines for generator banners
    try:
        with path.open("rb") as f:
            head = f.read(2048).decode("utf-8", "ignore").lower()
        for marker in ("generated by", "do not edit", "@generated",
                       "this file is automatically generated"):
            if marker in head:
                return True
    except OSError:
        pass
    return False

def language_for(path: Path) -> str | None:
    if path.name in EXTENSIONLESS:
        return EXTENSIONLESS[path.name]
    lang = LANG_BY_EXT.get(path.suffix.lower())
    if lang:
        return lang
    # shebang fallback for extensionless scripts
    try:
        with path.open("rb") as f:
            head = f.read(80)
        if head.startswith(b"#!"):
            line = head.decode("ascii", "ignore").splitlines()[0]
            if "python" in line: return "python"
            if "node"   in line: return "javascript"
            if "bash" in line or "sh" in line: return "shell"
    except OSError:
        pass
    return None

def is_binary(path: Path, sample: int = 4096) -> bool:
    try:
        with path.open("rb") as f:
            chunk = f.read(sample)
        if b"\x00" in chunk:
            return True
        # heuristic: >30% non-printable bytes → binary
        text_chars = bytes(range(32, 127)) + b"\n\r\t\f\b"
        nontext = sum(1 for b in chunk if b not in text_chars)
        return nontext / max(len(chunk), 1) > 0.30
    except OSError:
        return True
```

Combine with `pathspec` for `.gitignore` + `.agentignore`
(see [24. Permissions](24-permissions.md)) and the secret filter from
[§12.1](12-secret-redaction.md):

```python
import pathspec

def load_specs(repo_path: Path) -> pathspec.PathSpec:
    patterns = []
    for name in (".gitignore", ".agentignore"):
        f = repo_path / name
        if f.exists():
            patterns += f.read_text().splitlines()
    return pathspec.PathSpec.from_lines("gitwildmatch", patterns)

def should_index(path: Path, repo_root: Path, spec) -> tuple[bool, str]:
    rel = path.relative_to(repo_root)
    if any(part in IGNORE_DIRS for part in rel.parts):
        return False, "ignored-dir"
    if spec.match_file(str(rel)):
        return False, "gitignore"
    if is_secret_path(path):                         # see 12.1
        return False, "secret"
    if is_generated(path):
        return False, "generated"
    lang = language_for(path)
    if lang is None:
        return False, "unknown-lang"
    try:
        st = path.stat()
        if st.st_size == 0:
            return False, "empty"
        if st.st_size > MAX_FILE_BYTES:
            return False, "too-large"
    except OSError:
        return False, "stat-failed"
    if is_binary(path):
        return False, "binary"
    return True, "ok"
```

> Production: prefer `git ls-files` over `rglob` to start. It already
> respects `.gitignore`, `.git/info/exclude`, and submodule boundaries
> — and it's an order of magnitude faster than walking filesystems
> with millions of `node_modules` entries.

## 1.2 Walk the tree safely

Two non-obvious correctness traps: **symlink loops** and
**encoding detection**.

```python
import codecs

def walk_repo(repo_root: Path):
    """Yield files without following symlinks (prevents infinite loops)."""
    seen_inodes = set()
    for dirpath, dirnames, filenames in os.walk(repo_root, followlinks=False):
        # in-place prune so os.walk doesn't even descend
        dirnames[:] = [d for d in dirnames if d not in IGNORE_DIRS]
        for name in filenames:
            p = Path(dirpath) / name
            try:
                st = p.stat()
            except OSError:
                continue
            key = (st.st_dev, st.st_ino)               # hardlink dedup
            if key in seen_inodes:
                continue
            seen_inodes.add(key)
            yield p

def read_text(path: Path) -> str | None:
    """UTF-8 first, then chardet-style fallbacks. Returns None on failure."""
    raw = path.read_bytes()
    # strip BOM if present
    for bom, enc in (
        (codecs.BOM_UTF8, "utf-8-sig"),
        (codecs.BOM_UTF16_LE, "utf-16"),
        (codecs.BOM_UTF16_BE, "utf-16"),
    ):
        if raw.startswith(bom):
            try: return raw.decode(enc)
            except UnicodeDecodeError: pass
    for enc in ("utf-8", "utf-16", "latin-1"):         # latin-1 always succeeds
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return None
```

## 1.3 Chunking — symbol-aware first, lines as fallback

Symbol-aware chunking is the single biggest retrieval-quality lever.
A function or class is a semantic unit; cutting it in half destroys
recall.

```python
import ast

def chunk_python(path: Path, source: str, max_lines: int = 80) -> list[dict]:
    """One chunk per top-level def/class; emit *contiguous* leftover ranges
    so line numbers stay correct for the patcher."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return chunk_lines(source, max_lines=max_lines)

    lines = source.splitlines()
    spans = []                 # (start_line, end_line, symbol, kind)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            spans.append((node.lineno,
                          getattr(node, "end_lineno", node.lineno),
                          node.name, type(node).__name__))
    spans.sort()

    out, cursor = [], 1
    for start, end, name, kind in spans:
        # contiguous leftover BEFORE this symbol → its own chunk
        if start > cursor:
            body = "\n".join(lines[cursor - 1: start - 1])
            if body.strip():
                out.append({"start_line": cursor, "end_line": start - 1,
                            "content": body, "symbol": "<module>",
                            "kind": "Module"})
        body = "\n".join(lines[start - 1: end])
        for sub in _split_window(body, start, max_lines):
            sub["symbol"], sub["kind"] = name, kind
            out.append(sub)
        cursor = end + 1
    # trailing leftover
    if cursor <= len(lines):
        body = "\n".join(lines[cursor - 1:])
        if body.strip():
            out.append({"start_line": cursor, "end_line": len(lines),
                        "content": body, "symbol": "<module>",
                        "kind": "Module"})
    return out

def chunk_markdown(source: str, max_lines: int = 120) -> list[dict]:
    """Split Markdown by ATX headings (#, ##, ###) so each chunk is a section."""
    lines = source.splitlines()
    breaks = [i for i, l in enumerate(lines) if l.lstrip().startswith("#")]
    if not breaks:
        return chunk_lines(source, max_lines=max_lines)
    breaks.append(len(lines))
    out = []
    for a, b in zip(breaks, breaks[1:]):
        body = "\n".join(lines[a:b])
        heading = lines[a].lstrip("# ").strip() or "<section>"
        for sub in _split_window(body, a + 1, max_lines):
            sub["symbol"], sub["kind"] = heading, "Heading"
            out.append(sub)
    return out

def chunk_notebook(source: str) -> list[dict]:
    """Extract code cells from a .ipynb JSON; one chunk per code cell."""
    try:
        nb = json.loads(source)
    except json.JSONDecodeError:
        return []
    out, line = [], 1
    for i, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        body = "".join(cell.get("source", []))
        if not body.strip():
            continue
        n = body.count("\n") + 1
        out.append({"start_line": line, "end_line": line + n - 1,
                    "content": body, "symbol": f"cell[{i}]", "kind": "Cell"})
        line += n
    return out

def _split_window(text: str, start_line: int, max_lines: int, overlap: int = 8):
    lines = text.splitlines()
    if len(lines) <= max_lines:
        return [{"start_line": start_line,
                 "end_line": start_line + len(lines) - 1,
                 "content": text}]
    out, i = [], 0
    while i < len(lines):
        j = min(i + max_lines, len(lines))
        out.append({"start_line": start_line + i,
                    "end_line":   start_line + j - 1,
                    "content":    "\n".join(lines[i:j])})
        if j == len(lines): break
        i = j - overlap
    return out

def chunk_lines(text: str, max_lines: int = 60, overlap: int = 10):
    return _split_window(text, start_line=1, max_lines=max_lines, overlap=overlap)

def chunk_file(path: Path, source: str, lang: str) -> list[dict]:
    if path.suffix == ".ipynb":
        return chunk_notebook(source)
    if lang == "python":
        return chunk_python(path, source)
    if lang == "markdown":
        return chunk_markdown(source)
    # for JS/TS/Go/Rust/Java use tree-sitter (see 3.6); same shape
    # if tree-sitter not installed, fall through to line chunks
    return chunk_lines(source)
```

**Cap chunks per file** so a 50,000-line minified bundle that slipped
the binary check can't dominate the index:

```python
def chunk_file_capped(path, source, lang):
    chunks = chunk_file(path, source, lang)
    if len(chunks) > MAX_CHUNKS_FILE:
        # keep evenly-spaced sample so big files are still partially searchable
        step = len(chunks) // MAX_CHUNKS_FILE
        chunks = chunks[::step][:MAX_CHUNKS_FILE]
    return chunks
```

**Token-cap each chunk** to the embedder's context. The default
`LocalEmbedder` (`all-MiniLM-L6-v2`) caps at **512** tokens; opt-in
cloud models go up to ~8k. Use the embedder's own tokenizer (free,
no extra dep) and fall back to a whitespace approximation when none
is available — we deliberately avoid the paid `tiktoken` cl100k
encoder for the default path:

```python
EMBED_TOKEN_LIMIT = 480           # leaves headroom under the 512 cap

def truncate_to_tokens(text: str, limit: int = EMBED_TOKEN_LIMIT,
                       tokenizer=None) -> str:
    """Truncate using the embedder's own tokenizer when available.
    Default LocalEmbedder exposes one; otherwise approximate via words."""
    if tokenizer is not None:                    # e.g. HF AutoTokenizer
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) <= limit:
            return text
        return tokenizer.decode(ids[:limit])
    # zero-dep fallback: ~1 word ≈ 1.3 tokens for code
    words = text.split()
    if len(words) * 1.3 <= limit:
        return text
    return " ".join(words[: int(limit / 1.3)])
```

## 1.4 Pre-redact secrets inside chunk content

A path-level filter ([§12.1](12-secret-redaction.md)) is necessary but
not sufficient — keys leak into normal source files (config defaults,
test fixtures, comments). Run `redact()` on every chunk **before** it
ever reaches the embedding API:

```python
from agent.secrets import redact      # see 12.2

def safe_chunk(c: dict) -> dict:
    text, hits = redact(c["content"])
    c["content"] = text
    if hits:
        c["redacted"] = hits
    return c
```

## 1.5 Enrich, dedup, then embed

### 1.5.1 Chunk enrichment (recall lift)

Before embedding, prepend a tiny header with file path + symbol +
language. Cosine similarity then matches on filename and class name
too, not just code body. This is the single biggest free-recall win
after BM25.

```python
def enrich(rec: dict) -> str:
    head = (
        f"FILE: {rec['path']}\n"
        f"LANG: {rec['lang']}\n"
        f"SYMBOL: {rec.get('symbol') or '-'}  ({rec.get('kind') or '-'})\n"
        f"LINES: {rec['start_line']}-{rec['end_line']}\n"
        "---\n"
    )
    return head + rec["content"]
```

### 1.5.2 Choose an embedding model (default: free + local)

The project ships with **`LocalEmbedder`** as the default — a free,
on-CPU model that runs without an API key or network. The runtime is
**`fastembed`** (ONNX-quantised, no PyTorch dep) — the same library
already used by `FastembedBM25Index` (§1.6), so the dense + sparse
paths share one model loader and one cache. Cloud / paid models are
opt-in via `[embedding] backend = "openai"|"voyage"|"cohere"`.

The rule of thumb (echoed in the Qdrant docs): **smaller dim = faster /
cheaper, larger dim = more accurate.** Defaults pick the speed end;
swap to a BGE / E5 row when retrieval quality is the bottleneck.

| Backend `[embedding].backend` | Model (default)                        | Dim  | Cost  | Notes                                            |
|-------------------------------|----------------------------------------|------|-------|--------------------------------------------------|
| **`local`** *(default — speed)* | [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) |  384 | free  | `fastembed` ONNX, ~80 MB, 14k chunks/min on a laptop |
| `local` *(accuracy upgrade)*  | `BAAI/bge-small-en-v1.5`               |  384 | free  | `fastembed` native; stronger than MiniLM, same speed |
| `local` *(higher accuracy)*   | `BAAI/bge-base-en-v1.5`                |  768 | free  | `fastembed` native; ~2× MiniLM cost, +5–10 NDCG  |
| `local` *(higher accuracy)*   | `intfloat/e5-base-v2`                  |  768 | free  | `fastembed` native; strong on natural-language queries |
| `local` *(SOTA quality)*      | `BAAI/bge-large-en-v1.5`               | 1024 | free  | `fastembed` native; GPU recommended              |
| `local` (code-tuned)          | `nomic-embed-code` *(open weights)*    |  768 | free  | best free option for code; via `sentence-transformers` fallback |
| `local` (code-tuned)          | `jina-embeddings-v2-code` *(open)*     |  768 | free  | `fastembed` native                                |
| `openai`                      | `text-embedding-3-small`               | 1536 | paid  | $0.02 / 1M tok                                   |
| `openai`                      | `text-embedding-3-large`               | 3072 | paid  | $0.13 / 1M tok                                   |
| `voyage`                      | `voyage-code-3`                        | 1024 | paid  | top code-search benchmark                        |

Whichever you pick, persist the **model name + dim + version** in
every record (§1.8) so a swap forces a rebuild. Default install =
**zero external services**: a fresh `python -m agent` indexes a 10k-
file repo with no API key configured.

### 1.5.3 Dedup identical chunks (license headers, codegen)

Before embedding, hash each chunk's *content* and skip ones already
in the embedding cache. License headers, copyright banners, and
generated boilerplate then cost you exactly one embedding.

```python
import sqlite3

class EmbedCache:
    """sha → vector. Survives restarts, shared across indexes."""
    def __init__(self, path: str = ".agent/embed-cache.db"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS emb (sha TEXT PRIMARY KEY, model TEXT, vec BLOB)")

    def get(self, sha: str, model: str):
        row = self.db.execute(
            "SELECT vec FROM emb WHERE sha=? AND model=?", (sha, model)).fetchone()
        return None if row is None else np.frombuffer(row[0], dtype=np.float32).tolist()

    def put(self, sha: str, model: str, vec: list[float]):
        self.db.execute("INSERT OR REPLACE INTO emb VALUES (?,?,?)",
                        (sha, model, np.asarray(vec, dtype=np.float32).tobytes()))
```

### 1.5.4 Cost guard (only for paid backends)

The default `LocalEmbedder` is free — the cost gate short-circuits to
$0 and never fires. It only matters once a user opts into a paid
provider, at which point we refuse to silently bill them $50 because
they pointed the agent at a monorepo by mistake.

```python
EMBED_PRICE_PER_1M = {                       # USD per 1M tokens; absent => free
    # default backend (local) deliberately not listed
    "text-embedding-3-small": 0.02,
    "text-embedding-3-large": 0.13,
    "voyage-code-3":           0.18,
}

def estimate_embed_cost(records: list[dict], model: str) -> float:
    if model not in EMBED_PRICE_PER_1M:        # free / local
        return 0.0
    total_tok = sum(count_tokens(r["content"]) for r in records)
    return total_tok / 1_000_000 * EMBED_PRICE_PER_1M[model]

def cost_gate(records, model, max_usd: float):
    cost = estimate_embed_cost(records, model)
    if cost > max_usd:
        raise RuntimeError(
            f"refusing to embed: estimated ${cost:.2f} > cap ${max_usd:.2f}")
```

### 1.5.5 Batched, resumable, retried embedding

Single-call embedding is the #1 reason indexers feel slow. Batch
aggressively, **resume from a checkpoint** so a Ctrl-C on a 10-minute
index doesn't waste the work, and **stamp every record** with the
embedder's name + version.

The defaults below use the free `LocalEmbedder` — a single in-process
**`fastembed`** (ONNX) model, the same runtime that powers
`FastembedBM25Index` (§1.6). No PyTorch / `sentence-transformers`
download, no API key. Local inference is CPU-bound, so we batch
heavily but **don't** spin up many threads (threads fight for the same
Python GIL + BLAS); cloud backends override `EMBED_WORKERS` to 4–8.

```python
import numpy as np, time

EMBED_BACKEND  = "local"                  # "local" (default) | "openai" | "voyage" | "cohere"
EMBED_MODEL    = "sentence-transformers/all-MiniLM-L6-v2"   # default — free, local
EMBED_DIM      = 384
EMBED_BATCH    = 64                       # local: GPU-friendly; cloud: bump to 96
EMBED_WORKERS  = 1                        # local CPU → 1; cloud → 4
INDEX_VERSION  = 4                        # bump when chunking changes
CHECKPOINT     = Path(".agent/embed.ckpt")

# The actual embed_batch() lives behind the Embedder ABC (see
# index/embedder.py). The default LocalEmbedder.embed_batch() runs
# the fastembed ONNX runtime (same dep as FastembedBM25Index in §1.6):
#
#     from fastembed import TextEmbedding
#     model = TextEmbedding(EMBED_MODEL)                  # cached on disk
#     # fastembed already L2-normalises and yields np.float32
#     return list(model.embed(texts, batch_size=EMBED_BATCH))
#
# Models fastembed doesn't ship (e.g. nomic-embed-code) fall back to
# `sentence-transformers` automatically — same .embed_batch() contract.
# OpenAIEmbedder / VoyageEmbedder / CohereEmbedder wrap the same
# .embed_batch(texts) -> list[list[float]] contract and add
# llm_call_resilient(...) backoff (§16).

def embed_batch(texts: list[str]) -> list[list[float]]:
    """Indirected through the configured Embedder backend. See §2 of
    [README.md](README.md#world-class-folder-structure) for the ABC."""
    return EMBEDDER.embed_batch(texts)        # injected at startup

def embed_all(records: list[dict], cache: EmbedCache,
              workers: int = EMBED_WORKERS, on_progress=None) -> None:
    """Mutates records in place: each gets a 'vector' field."""
    todo = []                              # records that need a fresh call
    for r in records:
        cached = cache.get(r["chunk_sha"], EMBED_MODEL)
        if cached is not None:
            r["vector"] = cached
        else:
            todo.append(r)

    done = json.loads(CHECKPOINT.read_text()) if CHECKPOINT.exists() else {}
    todo = [r for r in todo if r["id"] not in done]

    batches = [todo[i:i+EMBED_BATCH] for i in range(0, len(todo), EMBED_BATCH)]

    def _run_batch(b):
        return embed_batch([enrich(r) for r in b])

    if workers > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_run_batch, batches))
    else:
        # default LocalEmbedder is CPU-bound; threads only add overhead
        results = [_run_batch(b) for b in batches]

    for batch, vecs in zip(batches, results):
        for r, v in zip(batch, vecs):
            r["vector"] = v
            cache.put(r["chunk_sha"], EMBED_MODEL, v)
            done[r["id"]] = 1
        CHECKPOINT.write_text(json.dumps(done))
        if on_progress:
            on_progress(len(done), len(todo) + len(done))

    # restore vectors for cache hits we set above
    for r in records:
        if "vector" not in r:
            r["vector"] = cache.get(r["chunk_sha"], EMBED_MODEL)
    CHECKPOINT.unlink(missing_ok=True)
```

## 1.6 Hybrid index — dense + sparse (BM25)

Dense embeddings miss exact-match queries (`AGENT_API_KEY`,
`re.compile`, a CamelCase symbol). BM25 nails them. Build both;
[2. RAG search](02-rag-search.md) fuses the scores via Reciprocal Rank
Fusion. Without this step recall typically drops 20–40% on
identifier-heavy queries.

The default sparse backend is **`FastembedBM25Index`** — free,
open-source, loads once via `fastembed.SparseTextEmbedding("Qdrant/bm25")`
(see the [Qdrant/bm25 model card on Hugging Face](https://huggingface.co/Qdrant/bm25);
the same `fastembed` runtime already used by `LocalEmbedder`). Each
document is encoded to a sparse vector of `(token_hash_index, idf_value)`
pairs; queries are scored client-side by sparse dot product. No
external services. `RankBM25Index` (pure-Python `rank_bm25`) is the
zero-extra-dep fallback; SPLADE / BGE-M3 are heavyweight opt-ins.

```python
# Default backend — fastembed + Qdrant/bm25 (free, open-source IDF model)
from fastembed import SparseTextEmbedding
import numpy as np

_BM25_MODEL = SparseTextEmbedding(model_name="Qdrant/bm25")  # cached after 1st load

def encode_bm25(texts: list[str]) -> list["SparseEmbedding"]:
    # Each SparseEmbedding has .indices (token-hash int32) + .values (float32 IDF).
    return list(_BM25_MODEL.embed(texts))

def bm25_score(query_emb, doc_embs) -> np.ndarray:
    # Sparse dot product: sum of values where query indices intersect doc indices.
    q_idx, q_val = query_emb.indices, query_emb.values
    out = np.zeros(len(doc_embs), dtype=np.float32)
    for i, d in enumerate(doc_embs):
        common, qi, di = np.intersect1d(q_idx, d.indices, return_indices=True)
        if common.size:
            out[i] = float((q_val[qi] * d.values[di]).sum())
    return out
```

The zero-extra-dep alternative is the original `rank_bm25` path, kept
for environments where `fastembed` cannot download the tokenizer model:

```python
# Alternative — enable via [bm25] backend = "rank_bm25" in config.toml
from rank_bm25 import BM25Okapi      # pip install rank_bm25 — free, in-process
import re

def tokenize(text: str) -> list[str]:
    # split on non-word AND camelCase / snake_case boundaries
    return [t.lower() for t in re.findall(r"[A-Za-z][a-z0-9]*|[0-9]+", text) if t]

def build_bm25_rank(records: list[dict]) -> BM25Okapi:
    return BM25Okapi([tokenize(r["content"]) for r in records])
```

Persist the chosen backend's data alongside the dense vectors so the
sparse index reloads instantly without re-tokenizing or re-encoding
(`bm25_fastembed.npz` of indices + values for the default,
`bm25_rank.pkl` for the alternative).

## 1.7 Storage — default `NumpyCosineStore` (free, custom cosine model)

The project's **default** vector store is a 100-line custom similarity
model using cosine similarity over a single `numpy.ndarray`. No
external database, no server, no API key, no network. It scales
comfortably to ~10⁶ chunks on a laptop, which covers nearly every
real repository. Heavyweight backends (Chroma / FAISS / Qdrant /
LanceDB / pgvector) are demoted to opt-in alternatives selected via
`[index] backend = "chroma" | "faiss" | "qdrant"` in `config.toml`.

All backends conform to the same `VectorStore` ABC so swapping is a
one-line config change — no call-site touches anywhere in §2 / §6 /
§22.

```python
from abc import ABC, abstractmethod
from pathlib import Path
import json, numpy as np

class VectorStore(ABC):
    """ABC every backend implements. Default = NumpyCosineStore."""
    meta: dict                           # embed_model / embed_dim / index_version

    @abstractmethod
    def upsert(self, records: list[dict]): ...
    @abstractmethod
    def query(self, vector: list[float], k: int,
              where: dict | None = None) -> list[dict]: ...
    @abstractmethod
    def delete(self, ids: list[str]): ...
    @abstractmethod
    def get_by_paths(self, paths: set[str]) -> list[dict]: ...
    @abstractmethod
    def stats(self) -> dict: ...


class NumpyCosineStore(VectorStore):
    """DEFAULT backend — custom cosine-similarity model, free, in-process.

    - Vectors are L2-normalised on insert, so cosine sim == dot product.
    - One `vectors @ q` matmul per query (NumPy / BLAS, multi-threaded).
    - Persists to .agent/index/vectors.npz (float32) + meta.jsonl.
    - Memory: 4 * dim * n_chunks bytes (10k chunks * 384 dim ≈ 15 MB).
    - No external service. No network. No API key.
    """

    def __init__(self, path: str = ".agent/index",
                 embed_model: str = EMBED_MODEL,
                 embed_dim:   int = EMBED_DIM,
                 index_version: int = INDEX_VERSION):
        self.dir   = Path(path); self.dir.mkdir(parents=True, exist_ok=True)
        self.vfile = self.dir / "vectors.npz"
        self.mfile = self.dir / "meta.jsonl"
        self.meta  = {"embed_model": embed_model, "embed_dim": embed_dim,
                      "index_version": index_version}
        self._load()

    # ---------- persistence ----------
    def _load(self):
        if self.vfile.exists():
            blob = np.load(self.vfile, allow_pickle=False)
            self._vecs = blob["vectors"].astype(np.float32, copy=False)
            self._ids  = blob["ids"].tolist()
        else:
            self._vecs = np.zeros((0, self.meta["embed_dim"]), dtype=np.float32)
            self._ids  = []
        self._meta_by_id: dict[str, dict] = {}
        if self.mfile.exists():
            for line in self.mfile.read_text().splitlines():
                m = json.loads(line); self._meta_by_id[m["id"]] = m
        self._idx_by_id = {i: n for n, i in enumerate(self._ids)}

    def _flush(self):
        np.savez(self.vfile, vectors=self._vecs,
                 ids=np.asarray(self._ids, dtype=object))
        with self.mfile.open("w") as f:
            for i in self._ids:
                f.write(json.dumps(self._meta_by_id[i]) + "\n")

    # ---------- VectorStore API ----------
    def upsert(self, records: list[dict]):
        if not records: return
        new_vecs, new_ids = [], []
        for r in records:
            v = np.asarray(r["vector"], dtype=np.float32)
            v /= max(float(np.linalg.norm(v)), 1e-12)        # L2-normalise
            self._meta_by_id[r["id"]] = {k: v_ for k, v_ in r.items()
                                         if k != "vector"}
            if r["id"] in self._idx_by_id:
                self._vecs[self._idx_by_id[r["id"]]] = v
            else:
                self._idx_by_id[r["id"]] = len(self._ids)
                self._ids.append(r["id"])
                new_vecs.append(v)
                new_ids.append(r["id"])
        if new_vecs:
            self._vecs = np.vstack([self._vecs, np.stack(new_vecs)])
        self._flush()

    def query(self, vector, k, where=None):
        if len(self._ids) == 0: return []
        q = np.asarray(vector, dtype=np.float32)
        q /= max(float(np.linalg.norm(q)), 1e-12)
        scores = self._vecs @ q                              # cosine sim
        # cheap metadata pre-filter (dict equality on a small set of keys)
        candidate = np.arange(len(self._ids))
        if where:
            mask = np.array([
                all(self._meta_by_id[self._ids[i]].get(k) == v
                    for k, v in where.items())
                for i in candidate])
            candidate = candidate[mask]
            scores    = scores[candidate]
        top = candidate[np.argpartition(-scores, min(k, len(scores)-1))[:k]]
        top = top[np.argsort(-self._vecs[top] @ q)]
        return [{**self._meta_by_id[self._ids[i]],
                 "id":    self._ids[i],
                 "score": float(self._vecs[i] @ q)} for i in top]

    def delete(self, ids):
        if not ids: return
        keep = [n for n, i in enumerate(self._ids) if i not in set(ids)]
        self._vecs = self._vecs[keep]
        self._ids  = [self._ids[n] for n in keep]
        for i in ids: self._meta_by_id.pop(i, None)
        self._idx_by_id = {i: n for n, i in enumerate(self._ids)}
        self._flush()

    def get_by_paths(self, paths):
        ps = set(paths)
        return [m for m in self._meta_by_id.values() if m.get("path") in ps]

    def stats(self):
        return {"backend": "numpy-cosine", "n": len(self._ids),
                **self.meta}
```

> **Opt-in alternatives** (`[index] backend = …`):
>
> - `chroma` — `ChromaStore` (`store_chroma.py`); embeds HNSW.
> - `faiss` — `FaissStore` (`store_faiss.py`); in-process, no server,
>   needed once you exceed ~10⁶ chunks.
> - `qdrant` — `QdrantStore` (`store_qdrant.py`); Rust server, fast
>   filters, multi-tenant.
> - `lancedb` / `pgvector` — same `VectorStore` ABC contract.
>
> All adapters expose the same `upsert / query / delete / get_by_paths`
> surface, so the rest of the indexer doesn't change.

## 1.8 Build the index

```python
import hashlib, time

def file_hash(content: str) -> str:
    # blake2b is faster than sha1 and not deprecated
    return hashlib.blake2b(content.encode("utf-8"), digest_size=20).hexdigest()

def chunk_id(path: str, chunk_idx: int, sha: str) -> str:
    # content-addressed: stable across runs, dedup-friendly
    return f"{sha[:12]}::{path}::{chunk_idx}"

def index_file(path: Path, repo_root: Path, lang: str) -> list[dict]:
    text = read_text(path)
    if text is None:
        return []
    sha   = file_hash(text)
    rel   = str(path.relative_to(repo_root))
    st    = path.stat()
    chunks = chunk_file_capped(path, text, lang)
    out = []
    for i, ch in enumerate(chunks):
        ch = safe_chunk(ch)                              # 12 redaction
        ch["content"] = truncate_to_tokens(ch["content"])
        chunk_sha = file_hash(ch["content"])             # for embed dedup (1.5.3)
        out.append({
            "id":            chunk_id(rel, i, sha),
            "path":          rel,
            "chunk_id":      i,
            "symbol":        ch.get("symbol"),
            "kind":          ch.get("kind"),
            "start_line":    ch["start_line"],
            "end_line":      ch["end_line"],
            "content":       ch["content"],
            "chunk_sha":     chunk_sha,
            "lang":          lang,
            "file_sha":      sha,
            "mtime_ns":      st.st_mtime_ns,             # int, FS-portable
            "size":          st.st_size,
            "embed_model":   EMBED_MODEL,
            "embed_dim":     EMBED_DIM,
            "index_version": INDEX_VERSION,
            "indexed_at":    time.time(),
            "redacted":      ch.get("redacted"),
        })
    return out

def build_index(repo_path: str, store: VectorStore,
                cache: EmbedCache | None = None,
                max_usd: float = 5.0,
                progress=None):
    repo  = Path(repo_path).resolve()
    spec  = load_specs(repo)
    paths = sorted(p for p in walk_repo(repo) if should_index(p, repo, spec)[0])
    # sorted() → deterministic order → stable IDs → reproducible runs

    # parallel parse + chunk (CPU-bound)
    with ThreadPoolExecutor(max_workers=os.cpu_count()) as pool:
        per_file = list(pool.map(
            lambda p: index_file(p, repo, language_for(p)), paths
        ))
    records = [r for chunks in per_file for r in chunks]

    cost_gate(records, EMBED_MODEL, max_usd=max_usd)            # 1.5.4
    embed_all(records, cache or EmbedCache(), on_progress=progress)

    # stream upserts so memory stays bounded on huge repos
    for i in range(0, len(records), 500):
        store.upsert(records[i:i+500])

    save_manifest(repo, paths)              # see 1.9
    return records
```

## 1.9 Incremental re-index — git-aware fast-skip, hash, mtime, deletes, renames

Three levels of fast-path, cheapest first:

1. **Git fast-skip** — if `HEAD` sha hasn't moved AND `git status
   --porcelain` is empty, the index is already current. Skip the whole
   walk.
2. **mtime+size match** — skip hashing the file body.
3. **content sha match** — mtime changed but bytes didn't (touch,
   format-on-save with no edit); skip embedding.

```python
import json, subprocess, os, tempfile

MANIFEST = Path(".agent/manifest.json")

def _atomic_write(path: Path, data: str):
    """Write to .tmp then rename — a crash leaves the old manifest intact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(data)
        os.replace(tmp, path)              # atomic on POSIX & NTFS
    except Exception:
        try: os.unlink(tmp)
        except OSError: pass
        raise

def _git(*args, cwd) -> str:
    return subprocess.run(["git", *args], cwd=cwd,
                          capture_output=True, text=True).stdout.strip()

def git_head(repo: Path) -> str | None:
    try:    return _git("rev-parse", "HEAD", cwd=repo)
    except Exception: return None

def worktree_clean(repo: Path) -> bool:
    return _git("status", "--porcelain", cwd=repo) == ""

def save_manifest(repo: Path, paths: list[Path]):
    data = {"_meta": {
        "head":          git_head(repo),
        "index_version": INDEX_VERSION,
        "embed_model":   EMBED_MODEL,
    }, "files": {}}
    for p in paths:
        st = p.stat()
        rel = str(p.relative_to(repo))
        text = read_text(p) or ""
        data["files"][rel] = {"mtime_ns": st.st_mtime_ns,
                              "size": st.st_size,
                              "sha": file_hash(text)}
    _atomic_write(MANIFEST, json.dumps(data))

def load_manifest() -> dict:
    if not MANIFEST.exists():
        return {"_meta": {}, "files": {}}
    return json.loads(MANIFEST.read_text())

def store_records_by_paths(store: VectorStore, paths: set[str]) -> list[dict]:
    """Return every record in `store` whose 'path' metadata is in `paths`.
    The default NumpyCosineStore implements this directly via
    `.get_by_paths()`; opt-in adapters (Chroma `.get(where=)`, Qdrant
    `scroll(filter=)`, FAISS sidecar map) override the same method."""
    if not paths:
        return []
    return store.get_by_paths(paths)

def reindex_changed(repo_path: str, store: VectorStore,
                    cache: EmbedCache | None = None) -> dict:
    repo = Path(repo_path).resolve()
    old  = load_manifest()
    meta = old.get("_meta", {})

    # rebuild from scratch on version / model swap
    if (meta.get("index_version") != INDEX_VERSION or
        meta.get("embed_model")   != EMBED_MODEL):
        return build_index(repo_path, store, cache=cache)

    # level 1: git fast-skip
    head = git_head(repo)
    if head and meta.get("head") == head and worktree_clean(repo):
        return {"changed": 0, "deleted": 0, "renamed": 0, "skipped": "git"}

    spec = load_specs(repo)
    seen, files_old = {}, old.get("files", {})
    paths = sorted(p for p in walk_repo(repo) if should_index(p, repo, spec)[0])

    changed_paths, sha_to_paths = [], {}
    for p in paths:
        rel = str(p.relative_to(repo))
        st  = p.stat()
        prev = files_old.get(rel)
        # level 2: mtime_ns + size match → skip hashing
        if prev and prev["mtime_ns"] == st.st_mtime_ns and prev["size"] == st.st_size:
            seen[rel] = prev
            sha_to_paths.setdefault(prev["sha"], []).append(rel)
            continue
        # level 3: hash to confirm
        text = read_text(p) or ""
        sha  = file_hash(text)
        rec  = {"mtime_ns": st.st_mtime_ns, "size": st.st_size, "sha": sha}
        if prev and prev["sha"] == sha:
            seen[rel] = rec
            continue
        changed_paths.append(p)
        seen[rel] = rec
        sha_to_paths.setdefault(sha, []).append(rel)

    deleted = [rel for rel in files_old if rel not in seen]
    # rename detection: same sha appears under a new path AND old path gone
    renames = []
    for rel in deleted:
        sha = files_old[rel]["sha"]
        twins = [r for r in sha_to_paths.get(sha, []) if r not in files_old]
        if twins:
            renames.append((rel, twins[0]))

    # purge deleted from store (renames purge the OLD path too)
    purge_paths = set(deleted)
    if purge_paths:
        ids = [m["id"] for m in store_records_by_paths(store, purge_paths)]
        store.delete(ids)

    # re-embed only truly-changed files (rename without content change is free)
    rename_olds = {old_rel for old_rel, _ in renames}
    truly_changed = [p for p in changed_paths
                     if str(p.relative_to(repo)) not in rename_olds]

    new_records = []
    for p in truly_changed:
        new_records += index_file(p, repo, language_for(p))

    if new_records:
        embed_all(new_records, cache or EmbedCache())
        # delete old chunks for these files first (chunk counts can differ)
        old_paths = {r["path"] for r in new_records}
        ids = [m["id"] for m in store_records_by_paths(store, old_paths)]
        store.delete(ids)
        store.upsert(new_records)

    _atomic_write(MANIFEST, json.dumps({
        "_meta": {"head": head, "index_version": INDEX_VERSION,
                  "embed_model": EMBED_MODEL},
        "files": seen,
    }))
    return {"changed": len(truly_changed), "deleted": len(deleted),
            "renamed": len(renames), "skipped": None}
```

> The full version stamps `INDEX_VERSION` and refuses to incrementally
> update across a version bump — it triggers a full rebuild instead.
> Same when `EMBED_MODEL` changes.

## 1.10 SCIP — emit a real code graph (optional, big win)

Vector search finds *similar* code; SCIP finds the *exact* definition
of a symbol and every call site, across languages, with correct
resolution of imports, generics, and overloads. This is what powers
Sourcegraph's "go to definition" across the public internet.

[SCIP](https://github.com/sourcegraph/scip) (Sourcegraph Code
Intelligence Protocol) is a protobuf format. Pre-built indexers exist
for every major language: `scip-python`, `scip-typescript`, `scip-go`,
`scip-java`, `scip-clang`, `scip-ruby`, `scip-rust-analyzer`.

```bash
# one-shot per language at index time
scip-python index --project-root . --output index.scip
scip-typescript index --output index-ts.scip
scip-go --output index-go.scip
```

Wire the SCIP file into the agent: load occurrences, expose two
tools (see [9. Tool / function calling](09-tool-calling.md)):

```python
import scip_pb2                                          # pip install scip-python

def load_scip(path: str = "index.scip"):
    idx = scip_pb2.Index()
    idx.ParseFromString(Path(path).read_bytes())
    return idx

def goto_definition(idx, file: str, line: int, col: int):
    for doc in idx.documents:
        if doc.relative_path != file: continue
        for occ in doc.occurrences:
            r = occ.range
            if r[0] == line - 1 and r[1] <= col <= r[2]:
                if occ.symbol_roles & scip_pb2.SymbolRole.Definition:
                    return {"file": file, "line": r[0] + 1}
                # else: look up symbol's definition occurrence
                ...

def find_references(idx, symbol: str):
    out = []
    for doc in idx.documents:
        for occ in doc.occurrences:
            if occ.symbol == symbol and not (occ.symbol_roles & scip_pb2.SymbolRole.Definition):
                out.append({"file": doc.relative_path, "line": occ.range[0] + 1})
    return out
```

Use the LSP path from [§19](19-lsp.md) for live editing; use SCIP at
index time for whole-repo cross-references the agent can search
without a live language server.

## 1.10.1 Query-time / index-time model parity

The single most-common silent failure: the index was built with the
default `LocalEmbedder` (`all-MiniLM-L6-v2`, 384 dim), but
`[§2 RAG search](02-rag-search.md)` got rewired to a different model
(say `nomic-embed-code`, 768 dim) without a rebuild. Dense queries
then return **garbage** — the cosine math still works, the results
just have no relationship to the query. Fail closed at load time.

```python
class IndexCompatibilityError(RuntimeError): pass

def assert_index_compatible(store: VectorStore, *, expected_model: str,
                            expected_dim: int, expected_version: int):
    meta = store.meta or {}
    if meta.get("embed_model") != expected_model:
        raise IndexCompatibilityError(
            f"index was built with {meta.get('embed_model')!r}, "
            f"current code expects {expected_model!r} — rebuild required")
    if meta.get("embed_dim") != expected_dim:
        raise IndexCompatibilityError(
            f"index dim {meta.get('embed_dim')} != expected {expected_dim}")
    if meta.get("index_version") != expected_version:
        raise IndexCompatibilityError(
            f"index_version {meta.get('index_version')} "
            f"!= current {expected_version} — rebuild required")
```

Call `assert_index_compatible(store, ...)` at the top of every
`RagPipeline.search()` (or once at startup). Cheap, catches the
long-tail of "why are my results suddenly bad?" tickets.

## 1.11 Live updates via file watcher

Manual re-index on every edit is annoying. Hook a watcher and debounce
events into one `reindex_changed` call.

```python
# pip install watchdog
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
import threading

class IndexWatcher(FileSystemEventHandler):
    def __init__(self, repo, store, debounce_s=1.5):
        self.repo, self.store, self.debounce = repo, store, debounce_s
        self.timer = None
        self.lock = threading.Lock()

    def _trigger(self):
        with self.lock:
            reindex_changed(self.repo, self.store)
            self.timer = None

    def on_any_event(self, event):
        if event.is_directory: return
        with self.lock:
            if self.timer: self.timer.cancel()
            self.timer = threading.Timer(self.debounce, self._trigger)
            self.timer.start()

def start_watcher(repo, store):
    obs = Observer()
    obs.schedule(IndexWatcher(repo, store), repo, recursive=True)
    obs.daemon = True
    obs.start()
    return obs
```

## Pitfalls

```text
- Reaching for Chroma/Qdrant on day 1 → default NumpyCosineStore is
                                        a 100-LOC cosine-sim model and
                                        handles ~10⁶ chunks for free
- Paying for embeddings on day 1      → default LocalEmbedder runs
                                        sentence-transformers on CPU,
                                        no key, no network
- Following symlinks                  → followlinks=False + inode dedup
- Silent decode errors                → errors="ignore" corrupts content;
                                        try utf-8 → utf-16 → latin-1
- Re-embedding everything             → manifest with (mtime_ns, size, sha);
                                        only hash on mtime/size mismatch
- mtime float precision varies        → use st_mtime_ns (int), not st_mtime
- Stale chunks after delete           → diff manifest; store.delete missing
- Stale chunks after rename           → detect via shared sha; remap path,
                                        skip re-embed
- Mixing embedding models             → INDEX_VERSION + embed_model in manifest
                                        meta; trigger full rebuild on swap
- Overlong chunks rejected by embedder→ truncate_to_tokens(...) using the
                                        embedder's own tokenizer (default
                                        LocalEmbedder caps at 512); paid
                                        cl100k/tiktoken is NOT required
- Single-call embedding               → batch (96/req) + parallel batches
- Crash mid-embed wastes the run      → EmbedCache (sha→vec) + checkpoint file
- Minified bundle slips in            → MAX_CHUNKS_FILE cap + GENERATED_GLOBS
                                        + "@generated" banner sniff
- Lockfiles flood the index           → explicit GENERATED_GLOBS
- Symbol cut in half by line chunks   → AST chunking (tree-sitter for
                                        non-Python)
- Markdown chunked by lines           → chunk_markdown by heading section
- .ipynb indexed as raw JSON          → chunk_notebook extracts code cells
- Identifier-heavy query, low recall  → add BM25 sparse index alongside dense
                                        AND prepend FILE/SYMBOL header before
                                        embedding (1.5.1)
- Generic embedding model on code     → default LocalEmbedder is fine
                                        for prose; for code-heavy repos
                                        switch to nomic-embed-code or
                                        jina-code (still free, local)
- JSON "vector store"                 → ad-hoc JSON dies at 5k chunks;
                                        the default NumpyCosineStore
                                        scales to ~10⁶ — swap to FAISS/
                                        Qdrant only when you blow past it
- Secrets embedded into vectors       → redact() inside safe_chunk; can't
                                        un-leak once stored at the provider
- Indexing untracked junk             → start from `git ls-files` not rglob
- Submodules walked twice             → os.walk inode dedup catches it
- Manifest corrupted on crash         → _atomic_write (tmp + os.replace)
- Surprise $50 embedding bill         → cost_gate before embed_all
- Non-deterministic chunk IDs         → sort paths before iterating
- Same chunk embedded N times         → EmbedCache keyed by chunk_sha
- No cross-file go-to-def             → emit SCIP at index time (1.10)
- Hash collisions                     → blake2b at 160 bits; SHA-1 also OK
                                        for this use case but slower
- Unbounded memory on huge repos      → stream upserts in batches of 500
- Re-walking unchanged repos          → git fast-skip on HEAD + clean tree
```

## Output record shape

```python
{
    "id":            "9f1c0d4e2a8b::src/image_search.py::2",
    "path":          "src/image_search.py",
    "chunk_id":      2,
    "symbol":        "search_for_images",
    "kind":          "FunctionDef",
    "start_line":    41,
    "end_line":      92,
    "content":       "def search_for_images(...):\n    ...",
    "chunk_sha":     "a1b2c3d4...",            # for embed dedup (1.5.3)
    "vector":        [0.012, -0.034, ...],     # len == EMBED_DIM
    "lang":          "python",
    "file_sha":      "9f1c0d4e2a8b...",
    "mtime_ns":      1730812345123000000,
    "size":          7421,
    "embed_model":   "sentence-transformers/all-MiniLM-L6-v2",  # default LocalEmbedder
    "embed_dim":     384,
    "index_version": 4,
    "indexed_at":    1730812400.0,
    "redacted":      None,                     # or ["AWS_ACCESS_KEY"]
}
```

This shape is the contract for [2. RAG search](02-rag-search.md)
(needs `vector`, `path`, `start_line`, `end_line`, `content`),
[3. AST parsing](03-ast-parsing.md) (`symbol`, `kind`),
[4. Patch editing](04-patch-editing.md) (`path`, `start_line`,
`end_line`), [12. Secret redaction](12-secret-redaction.md)
(`redacted`), and [20. Persistence](20-persistence.md) (`file_sha`,
`mtime`, `index_version`).


## Coding steps (class-based reference implementation)

A production-grade indexer is roughly **eight cooperating classes**.
Each owns one concern, is independently testable, and can be swapped
out (e.g. swap the default `NumpyCosineStore` for `QdrantStore`)
without touching the others. Compose them in `CodeIndexer.run()`.

```text
CodeIndexer  ──orchestrates──┐
   │                         │
   ├── RepoWalker            │  walk + filter (§1.1, §1.2)
   ├── FileReader            │  encoding / BOM / .ipynb (§1.2)
   ├── Chunker               │  AST / markdown / lines (§1.3)
   ├── SecretRedactor        │  pre-redact (§1.4, §12)
   ├── EmbedCache            │  sha → vec sqlite (§1.5.3)
   ├── Embedder              │  default LocalEmbedder (§1.5.5) — free, on CPU
   ├── BM25Index             │  sparse companion: default = FastembedBM25Index
   │                         │  (§1.6, fastembed + Qdrant/bm25, free);
   │                         │  alt = RankBM25Index (rank_bm25)
   ├── VectorStore           │  default NumpyCosineStore (§1.7) — free,
   │                         │  custom cosine model; opt-in: Chroma / FAISS /
   │                         │  Qdrant
   ├── Manifest              │  fast-skip state (§1.9)
   └── ScipGraph             │  optional code graph (§1.10)
```

### Step 0 — common dataclasses

```python
from dataclasses import dataclass, asdict, field
from pathlib import Path

@dataclass
class IndexConfig:
    repo_path:      Path
    # All defaults below describe the FREE, fully-local pipeline.
    embed_backend:  str   = "local"             # "local" | "openai" | "voyage" | "cohere"
    embed_model:    str   = EMBED_MODEL         # default = all-MiniLM-L6-v2 (free)
    embed_dim:      int   = EMBED_DIM           # default = 384
    embed_batch:    int   = EMBED_BATCH         # default = 64
    embed_workers:  int   = EMBED_WORKERS       # default = 1 (CPU local)
    index_backend:  str   = "numpy"             # "numpy" | "chroma" | "faiss" | "qdrant"
    bm25_backend:   str   = "fastembed"         # "fastembed" (default, Qdrant/bm25) | "rank_bm25"
    index_version:  int   = INDEX_VERSION
    max_usd:        float = 5.0                 # cost gate; ignored for backend="local"
    cache_path:     Path  = Path(".agent/embed-cache.db")
    manifest_path:  Path  = Path(".agent/manifest.json")
    store_path:     Path  = Path(".agent/index")  # NumpyCosineStore writes vectors.npz + meta.jsonl here
    bm25_path:      Path  = Path(".agent/bm25_fastembed.npz")  # FastembedBM25Index sidecar
                                                  # (".agent/bm25_rank.pkl" when bm25_backend="rank_bm25")

@dataclass
class ChunkRecord:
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

    def to_store(self) -> dict: return asdict(self)
```

### Step 1 — `RepoWalker`

```python
class RepoWalker:
    """Yields (path, lang) for every file that should be indexed."""

    def __init__(self, repo: Path):
        self.repo = repo.resolve()
        self.spec = load_specs(self.repo)

    def __iter__(self):
        for p in sorted(walk_repo(self.repo)):              # §1.2
            ok, _why = should_index(p, self.repo, self.spec)
            if not ok:
                continue
            lang = language_for(p)
            if lang:
                yield p, lang
```

### Step 2 — `FileReader`

```python
class FileReader:
    """Decode bytes to text with BOM + encoding fallback."""

    def read(self, path: Path) -> str | None:
        return read_text(path)                              # §1.2
```

### Step 3 — `Chunker`

```python
class Chunker:
    """Symbol-aware → markdown → notebook → line fallback."""

    def chunk(self, path: Path, source: str, lang: str) -> list[dict]:
        return chunk_file_capped(path, source, lang)        # §1.3
```

### Step 4 — `SecretRedactor`

```python
class SecretRedactor:
    """Wraps redact() so the rest of the pipeline never sees raw secrets."""

    def scrub(self, chunks: list[dict]) -> list[dict]:
        return [safe_chunk(c) for c in chunks]              # §1.4
```

### Step 5 — `EmbedCache` (already class-based, see §1.5.3)

```python
# class EmbedCache:  ...   # defined in §1.5.3
```

### Step 6 — `LocalEmbedder` (default) + `Embedder` ABC

The `Embedder` ABC lives in `index/embedder.py`; the **default**
concrete is `LocalEmbedder` in `index/embedder_local.py` (free, on CPU,
no API key). `OpenAIEmbedder` / `CohereEmbedder` are opt-in siblings
selected via `[embedding] backend = "…"`.

```python
# index/embedder.py
class Embedder(ABC):
    """ABC — one primary class per module (see README §OOP requirements)."""
    model: str
    dim:   int

    @abstractmethod
    def embed_batch(self, texts: list[str]) -> "np.ndarray": ...   # (N, dim) float32

# index/embedder_local.py
class LocalEmbedder(Embedder):
    """Default backend — free, offline, no key. Batched + resumable.
    Stamps records with model + dim so §1.10.1 parity check works."""

    def __init__(self, cfg: IndexConfig, cache: EmbedCache):
        self.cfg, self.cache = cfg, cache
        self.model, self.dim = cfg.embed_model, cfg.embed_dim

    def embed_batch(self, texts: list[str]) -> "np.ndarray":
        # Real impl loads `fastembed.TextEmbedding(self.model)` lazily
        # (same ONNX runtime as FastembedBM25Index in §1.6 — one dep,
        # one cache). Models fastembed doesn't ship fall through to
        # `sentence-transformers`. See §1.5.5 EMBEDDER singleton.
        return EMBEDDER.embed_batch(texts)                  # (N, dim) float32

    def embed(self, records: list[ChunkRecord], on_progress=None) -> None:
        # Reuse §1.5.5 embed_all(); mutates records in place,
        # writes through self.cache so re-runs skip already-embedded chunks.
        embed_all([asdict(r) for r in records], self.cache,
                  workers=self.cfg.embed_workers, on_progress=on_progress)
```

### Step 7 — `BM25Index` ABC + `FastembedBM25Index` (default) + `RankBM25Index`

```python
# index/bm25.py
class BM25Index(ABC):
    """Sparse companion to the dense store. One primary class per module
    (README §OOP requirements); concrete backends live in sibling files."""

    @abstractmethod
    def build(self, records: list[ChunkRecord]) -> None: ...
    @abstractmethod
    def query(self, query_text: str, k: int) -> list[tuple[int, float]]: ...
    @abstractmethod
    def save(self) -> None: ...
    @abstractmethod
    def load(self) -> "BM25Index": ...

# index/bm25_fastembed.py  —  DEFAULT (fastembed + Qdrant/bm25, free)
class FastembedBM25Index(BM25Index):
    """Sparse vectors via `fastembed.SparseTextEmbedding("Qdrant/bm25")`.
    Each doc → (indices, values); query scored by sparse dot product."""

    def __init__(self, sidecar: Path = Path(".agent/bm25_fastembed.npz")):
        self.sidecar = sidecar
        self._model  = None                 # lazy: avoid model download in tests
        self._idx: list["np.ndarray"]   = []   # per-doc int32 indices
        self._val: list["np.ndarray"]   = []   # per-doc float32 IDF values
        self.doc_ids: list[str]         = []

    def _ensure_model(self):
        if self._model is None:
            from fastembed import SparseTextEmbedding
            self._model = SparseTextEmbedding(model_name="Qdrant/bm25")

    def build(self, records: list[ChunkRecord]) -> None:
        self._ensure_model()
        self.doc_ids = [r.id for r in records]
        for emb in self._model.embed([r.content for r in records]):
            self._idx.append(emb.indices.astype("int32"))
            self._val.append(emb.values.astype("float32"))
        self.save()

    def query(self, query_text: str, k: int) -> list[tuple[int, float]]:
        self._ensure_model()
        q = next(iter(self._model.embed([query_text])))
        q_idx, q_val = q.indices, q.values
        scores = np.zeros(len(self.doc_ids), dtype="float32")
        for i, (d_idx, d_val) in enumerate(zip(self._idx, self._val)):
            common, qi, di = np.intersect1d(q_idx, d_idx, return_indices=True)
            if common.size:
                scores[i] = float((q_val[qi] * d_val[di]).sum())
        top = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
        top = top[np.argsort(-scores[top])]
        return [(int(i), float(scores[i])) for i in top if scores[i] > 0]

    def save(self) -> None:
        self.sidecar.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            self.sidecar, ids=np.array(self.doc_ids, dtype=object),
            offsets=np.array([0, *np.cumsum([len(a) for a in self._idx])]),
            indices=np.concatenate(self._idx) if self._idx else np.zeros(0, "int32"),
            values=np.concatenate(self._val)  if self._val else np.zeros(0, "float32"),
        )

    def load(self) -> "FastembedBM25Index":
        if not self.sidecar.exists(): return self
        z = np.load(self.sidecar, allow_pickle=True)
        offs = z["offsets"]; idx = z["indices"]; val = z["values"]
        self.doc_ids = list(z["ids"])
        self._idx = [idx[offs[i]:offs[i+1]] for i in range(len(offs)-1)]
        self._val = [val[offs[i]:offs[i+1]] for i in range(len(offs)-1)]
        return self

# index/bm25_rank.py  —  zero-extra-dep fallback ([bm25] backend = "rank_bm25")
class RankBM25Index(BM25Index):
    """Pure-Python BM25Okapi from `rank_bm25`. Persisted as pickle."""

    def __init__(self, sidecar: Path = Path(".agent/bm25_rank.pkl")):
        self.sidecar = sidecar
        self.index   = None
        self.doc_ids: list[str] = []

    def build(self, records: list[ChunkRecord]) -> None:
        self.doc_ids = [r.id for r in records]
        self.index   = BM25Okapi([tokenize(r.content) for r in records])
        self.save()

    def query(self, query_text: str, k: int) -> list[tuple[int, float]]:
        scores = self.index.get_scores(tokenize(query_text))
        top = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [(i, float(scores[i])) for i in top if scores[i] > 0]

    def save(self) -> None:
        import pickle
        self.sidecar.parent.mkdir(parents=True, exist_ok=True)
        self.sidecar.write_bytes(pickle.dumps({"ids": self.doc_ids,
                                               "bm25": self.index}))

    def load(self) -> "RankBM25Index":
        import pickle
        if self.sidecar.exists():
            blob = pickle.loads(self.sidecar.read_bytes())
            self.doc_ids, self.index = blob["ids"], blob["bm25"]
        return self
```

`CodeIndexer.__init__` (Step 9) takes a `BM25Index` injection —
`CLI._build_bm25(cfg)` returns `FastembedBM25Index()` by default, or
`RankBM25Index()` when `[bm25] backend = "rank_bm25"`.

### Step 8 — `Manifest`

```python
class Manifest:
    """Persisted (path → mtime_ns,size,sha) + meta. Atomic writes."""

    def __init__(self, path: Path):
        self.path = path

    def load(self) -> dict:
        if not self.path.exists():
            return {"_meta": {}, "files": {}}
        return json.loads(self.path.read_text())

    def save(self, head: str | None, files: dict[str, dict],
             cfg: IndexConfig) -> None:
        _atomic_write(self.path, json.dumps({
            "_meta": {"head": head, "index_version": cfg.index_version,
                      "embed_model": cfg.embed_model},
            "files": files,
        }))
```

### Step 9 — `CodeIndexer` (orchestrator)

```python
class CodeIndexer:
    """Top-level entry point. Compose once, call .run() or .reindex().

    Backends are injected (DI) — never instantiated inside this class.
    `CLI._build_store(cfg)` and `CLI._build_bm25(cfg)` (Step 10) pick
    the concrete `VectorStore` / `BM25Index` per `IndexConfig.*_backend`.
    """

    def __init__(self, cfg: IndexConfig, store: VectorStore, bm25: BM25Index):
        self.cfg       = cfg
        self.store     = store
        self.bm25      = bm25                  # injected ABC — default = FastembedBM25Index
        self.walker    = RepoWalker(cfg.repo_path)
        self.reader    = FileReader()
        self.chunker   = Chunker()
        self.redactor  = SecretRedactor()
        self.cache     = EmbedCache(str(cfg.cache_path))
        self.embedder  = LocalEmbedder(cfg, self.cache)   # default; swap via _build_embedder()
        self.manifest  = Manifest(cfg.manifest_path)

    # ---------- full build ----------
    def run(self, on_progress=None) -> list[ChunkRecord]:
        records: list[ChunkRecord] = []
        for path, lang in self.walker:
            text = self.reader.read(path)
            if text is None:
                continue
            file_sha = file_hash(text)
            rel      = str(path.relative_to(self.cfg.repo_path))
            st       = path.stat()
            chunks   = self.redactor.scrub(self.chunker.chunk(path, text, lang))
            for i, ch in enumerate(chunks):
                ch["content"] = truncate_to_tokens(ch["content"])
                records.append(ChunkRecord(
                    id           = chunk_id(rel, i, file_sha),
                    path         = rel,
                    chunk_id     = i,
                    symbol       = ch.get("symbol"),
                    kind         = ch.get("kind"),
                    start_line   = ch["start_line"],
                    end_line     = ch["end_line"],
                    content      = ch["content"],
                    chunk_sha    = file_hash(ch["content"]),
                    lang         = lang,
                    file_sha     = file_sha,
                    mtime_ns     = st.st_mtime_ns,
                    size         = st.st_size,
                    embed_model  = self.cfg.embed_model,
                    embed_dim    = self.cfg.embed_dim,
                    index_version= self.cfg.index_version,
                    indexed_at   = time.time(),
                    redacted     = ch.get("redacted"),
                ))

        cost_gate([asdict(r) for r in records],
                  self.cfg.embed_model, max_usd=self.cfg.max_usd)
        self.embedder.embed(records, on_progress=on_progress)
        self.bm25.build(records)
        self._upsert_streaming(records)
        self.manifest.save(git_head(self.cfg.repo_path),
                           self._file_state(), self.cfg)
        return records

    # ---------- incremental ----------
    def reindex(self) -> dict:
        # Delegates to the proven free function in §1.9 so the fast-skip
        # / mtime / sha / rename logic stays in ONE place.
        return reindex_changed(str(self.cfg.repo_path), self.store, self.cache)

    # ---------- helpers ----------
    def _upsert_streaming(self, records: list[ChunkRecord], batch: int = 500):
        for i in range(0, len(records), batch):
            self.store.upsert([r.to_store() for r in records[i:i + batch]])

    def _file_state(self) -> dict[str, dict]:
        out = {}
        for path, _lang in self.walker:
            st  = path.stat()
            rel = str(path.relative_to(self.cfg.repo_path))
            out[rel] = {"mtime_ns": st.st_mtime_ns, "size": st.st_size,
                        "sha": file_hash(self.reader.read(path) or "")}
        return out
```

### Step 10 — wire it up

```python
def _build_store(cfg: IndexConfig) -> VectorStore:
    """Defaults to the free NumpyCosineStore; swaps via [index] backend."""
    if cfg.index_backend == "chroma":
        from agent.index.store_chroma import ChromaStore
        return ChromaStore(str(cfg.store_path))
    if cfg.index_backend == "faiss":
        from agent.index.store_faiss import FaissStore
        return FaissStore(str(cfg.store_path))
    if cfg.index_backend == "qdrant":
        from agent.index.store_qdrant import QdrantStore
        return QdrantStore(str(cfg.store_path))
    return NumpyCosineStore(str(cfg.store_path),         # default — §1.7
                            embed_model=cfg.embed_model,
                            embed_dim=cfg.embed_dim,
                            index_version=cfg.index_version)

def _build_bm25(cfg: IndexConfig) -> BM25Index:
    if cfg.bm25_backend == "rank_bm25":
        from agent.index.bm25_rank import RankBM25Index
        return RankBM25Index(cfg.bm25_path)
    from agent.index.bm25_fastembed import FastembedBM25Index
    return FastembedBM25Index(cfg.bm25_path)             # default — §1.6

def main(repo: str):
    cfg   = IndexConfig(repo_path=Path(repo).resolve())
    store = _build_store(cfg)                              # default = NumpyCosineStore
    bm25  = _build_bm25(cfg).load()                        # default = FastembedBM25Index
    idx   = CodeIndexer(cfg, store, bm25)

    # First run
    records = idx.run(on_progress=lambda done, total:
                      print(f"embedded {done}/{total}"))
    print(f"indexed {len(records)} chunks")

    # Subsequent runs (cheap)
    print(idx.reindex())                                   # {"changed": 3, ...}

    # Optional live updates
    start_watcher(repo, store)                             # §1.11

if __name__ == "__main__":
    import sys; main(sys.argv[1])
```

### Class-responsibility cheatsheet

| Class            | Owns                              | Swap when                       |
|------------------|-----------------------------------|---------------------------------|
| `IndexConfig`    | All tunables in one frozen object | Tests / per-repo overrides      |
| `RepoWalker`     | Filesystem traversal + filtering  | Switch to `git ls-files`        |
| `FileReader`     | Bytes → text (BOM, encoding)      | Add per-language sniffers       |
| `Chunker`        | Source → semantic chunks          | Add tree-sitter languages (§3)  |
| `SecretRedactor` | Strip secrets from chunk content  | Add custom regex (§12)          |
| `EmbedCache`     | sha → vec persistence             | Move to Redis for shared teams  |
| `Embedder`       | LLM API calls + checkpoints       | Switch model (force rebuild)    |
| `BM25Index`      | Sparse keyword index (default `FastembedBM25Index` via `fastembed` + `Qdrant/bm25`, free; alt `RankBM25Index`) | Try SPLADE / BGE-M3 |
| `VectorStore`    | Dense persistence + similarity (default `NumpyCosineStore`, free, custom cosine model) | Swap to Chroma / FAISS / Qdrant when >10⁶ chunks |
| `Manifest`       | Fast-skip / incremental state     | Move into the vector DB itself  |
| `CodeIndexer`    | Orchestration + composition       | Wrap behind a CLI / HTTP API    |

Each class is unit-testable with a fixture repo of ~20 files; the
orchestrator's only test is "given a fixture, the right number of
records lands in a fake `VectorStore`."

### Class diagram

Composition (`◇──`) and data-flow (`──▶`) for the indexer. Read top-to-bottom
as the lifecycle of one `CodeIndexer.build()` call.

```text
               ┌────────────────────┐
               │   IndexConfig      │  (frozen, injected everywhere)
               └─────────┬──────────┘
                         │ injected into ▼
               ┌────────────────────┐
               │    CodeIndexer     │  ── orchestrator / facade
               └─┬────┬────┬────┬───┘
          ◇──────┘    │    │    └──────◇──────────────┐
          │           │    │                          │
          ▼           ▼    ▼                          ▼
  ┌────────────┐ ┌──────────┐ ┌──────────┐    ┌──────────────┐
  │ RepoWalker │ │FileReader│ │  Chunker │    │   Manifest   │
  │ (fs scan + │ │(bytes →  │ │(src →    │    │ (path → sha, │
  │  ignore)   │ │ text)    │ │ ChunkRec)│    │  fast-skip)  │
  └─────┬──────┘ └────┬─────┘ └────┬─────┘    └──────┬───────┘
        │  Path,lang   │ text       │ ChunkRecord    │ persists
        └──────────────┴────────────┤                ▼
                                    │           on-disk JSON
                                    ▼
                          ┌──────────────────┐
                          │ SecretRedactor   │  (§12 – strips keys)
                          └────────┬─────────┘
                                   │ clean ChunkRecord
            ┌──────────────────────┼───────────────────────┐
            ▼                      ▼                       ▼
   ┌────────────────┐     ┌─────────────────┐     ┌────────────────┐
   │   BM25Index    │     │    Embedder     │◇───▶│   EmbedCache   │
   │ (ABC — default│     │   (ABC — see   │     │                │
   │ = Fastembed   │     │  LocalEmbedder)│     │                │
   │ (sparse / kw)  │     │ (LLM API +      │     │ (sha → vec,    │
   │                │     │  checkpoints)   │     │  on-disk LRU)  │
   └────────┬───────┘     └────────┬────────┘     └────────────────┘
            │ sparse postings      │ dense vectors
            ▼                      ▼
   ┌────────────────┐     ┌─────────────────┐
   │  bm25 / disk   │     │  VectorStore    │  (Chroma / Qdrant /
   │  segment       │     │  (ANN persist)  │   pgvector — pluggable)
   └────────────────┘     └─────────────────┘

  Legend:  ◇── owns / composes      ──▶ produces / writes to
```

`CodeIndexer` is the only class outside this module imports; everything
else is an internal collaborator that can be swapped per the cheatsheet
without touching call sites in §2 / §6 / §22.

## Reference model cards

The two free defaults that ship out-of-the-box \u2014 both downloaded once
into the shared `fastembed` cache, no API key, no network thereafter:

- **Dense embedder:** [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
  \u2014 384-dim, ~80 MB, served via the `fastembed` ONNX runtime; used by
  `LocalEmbedder` (\u00a71.5.2). The Hugging Face card lists license, intended
  use, and alternative models in the same family.
- **Sparse retriever:** [`Qdrant/bm25`](https://huggingface.co/Qdrant/bm25)
  \u2014 the open-source IDF model loaded by
  `fastembed.SparseTextEmbedding("Qdrant/bm25")`; used by
  `FastembedBM25Index` (\u00a71.6). The card documents the tokenizer,
  language coverage, and the sparse-vector schema (`indices`, `values`).

