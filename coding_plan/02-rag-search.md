# 2. RAG search

> **Class contract** (see [README → OOP requirements](README.md#oop-requirements))
>
> | File | Class | Notes |
> |---|---|---|
> | `tools/rag_search.py`     | `RagSearchTool(Tool)` | thin `Tool` adapter; `__init__(pipeline: RagPipeline)`; `.run(query, k=None) -> dict` delegates to `pipeline.search()` |
> | `core/rag/pipeline.py`    | `RagPipeline`         | orchestrator: rewriter → retrievers → fuser → reranker → boosts → recency → mmr → graph → packer (§2.\* below) |
> | `core/rag/types.py`       | `RagConfig`, `Hit`    | dataclasses; tunables (`k_*`, `mmr_lambda`, `token_budget`, …) and unified result record |
> | `core/rag/rewriter.py`    | `QueryRewriter`       | `condense` / `hyde` / `decompose` methods + static `call_llm` |
> | `core/rag/retrievers.py`  | `DenseRetriever`, `BM25Retriever` (+ static `clean_query`), `SymbolRetriever`, `RipgrepRetriever`, `Retriever` (Protocol) | one `.run(query, k)` per stage; private `_MetaAdapter` shapes hits |
> | `core/rag/fuse.py`        | `RrfFuser`            | `.run` (RRF) + static `apply_boosts` (post-rerank score shaping) |
> | `core/rag/rerank.py`      | `CrossEncoderReranker`| lazy bge-reranker; static `adaptive_k` |
> | `core/rag/mmr.py`         | `MmrDiversifier`      | vector-aware `.run` + static `path_mmr` fallback |
> | `core/rag/graph.py`       | `GraphExpander`       | 1-hop SymbolIndex / SCIP defs |
> | `core/rag/recency.py`     | `RecencyBoost`        | git-mtime decay; classmethod `git_recent_files`, static `_git` |
> | `core/rag/pack.py`        | `ContextPacker`       | `.run` + static `expand` / `highlight` / `ntoks` |
> | `core/rag/cache.py`       | `QueryCache`, `QueryEmbedCache` (+ private `_SqliteCache` base) | sqlite-WAL caches |
> | `core/rag/crag.py`        | `CragGate`            | low-confidence escalation; reuses `QueryRewriter.call_llm` |
> | `core/rag/text.py`        | `IdentifierExtractor` | shared regex (`extract` / `has_any`) — only non-stage class |
> | `index/store.py`          | `VectorStore` (ABC)   | injected, not instantiated here — default `NumpyCosineStore` (§1.7) |
> | `index/embedder.py`       | `Embedder` (ABC)      | **`LocalEmbedder` is the default backend** (see [01](01-code-indexing.md)) |
>
> Wiring (in `CLI.__init__`, per [README §Final composition](README.md#final-composition-the-wiring)):
> `pipeline = RagPipeline(embedder, store, bm25, cfg=cfg.rag, …)`
> `tools.register(RagSearchTool(pipeline))`.
> **There are no free helper functions** in `agent.core.rag` — every
> behaviour ships as a method on the class above. Tests import the
> class directly.

Given a user query, find the most relevant chunks from the
[index](01-code-indexing.md) and hand them to the LLM as context — so
the model "knows" the repo without you sending the whole codebase.

This is the single biggest quality lever in the whole agent. The
difference between "Cursor-like" and "demo-toy" is **hybrid retrieval +
a real cross-encoder reranker + symbol-aware boosts + MMR diversity**.
Weighted-sum scoring (`alpha * dense + (1-alpha) * sparse`) is
abandoned in favour of **Reciprocal Rank Fusion (RRF)** because RRF is
scale-invariant, has no tunable, and consistently beats α-tuning in
TREC and BEIR.

> Related: [1. Code indexing](01-code-indexing.md), [3. AST parsing](03-ast-parsing.md), [10. Context budgeting](10-context-budgeting.md), [16. Resilience](16-resilience.md), [25. Prompt caching](25-prompt-caching.md)

```text
User query  +  recent chat turns  +  active-file context
  │
  ├──► conversation-aware rewrite (resolves "it", "that function")
  ├──► (optional) HyDE — LLM hallucinates an answer ───────────┐
  ├──► (optional) decomposition → N atomic sub-queries ────────┤
  │                                                             ▼
  │                              ┌──────────────────────────────────┐
  │                              │  4 retrievers run concurrently:  │
  ├──► dense   (LocalEmbedder §1.5.5,
  │             default — free, on CPU) ─────►│   • dense   top-100  │
  ├──► sparse  (default = FastembedBM25Index from
  │             §1.6, fastembed + Qdrant/bm25,
  │             free) ─────────────────────────►│   • sparse  top-100  │
  ├──► symbol  (SCIP from §1.10) ────────────►│   • symbol  top-50   │
  └──► (fallback) ripgrep ───────────────────►│   • lexical top-50   │
                                 └──────────────┬───────────────────┘
                                                │
                                Reciprocal Rank Fusion (RRF, k=60)
                                                │
                       metadata filters (lang, path∈/∉, mtime, !test, !vendor)
                                                │
                              Cross-encoder rerank top-50 → top-20
                              (default = BAAI/bge-reranker-v2-m3 —
                               free, local; Cohere rerank-3 / Voyage opt-in)
                                                │
                              SCIP graph expansion: pull defs/refs of
                              symbols cited in the surviving chunks
                                                │
                              MMR diversity (λ=0.5)  → adaptive top-k
                                                │
                              Parent-context expansion (±N lines)
                                                │
                              Recency / active-file / symbol-exact boosts
                                                │
                              CRAG self-judge: relevance score < τ?
                                                │   yes → one re-query with rewritten Q
                                                │
                              Citation highlight (mark matched lines)
                                                │
                              Token-budgeted context assembly
                                                ▼
                                        LLM-ready context
```

## 2.0 Contextual Retrieval (index-time prerequisite)

Anthropic's *Contextual Retrieval* (Sept 2024) showed that prepending
a 50–100-token LLM-generated **chunk context** ("this chunk is from
the `auth/oauth.py` module which handles Google OAuth callbacks; the
function below validates the state nonce…") cuts retrieval failure
rate by **49%** when combined with hybrid + reranker. It belongs at
index time, not query time — wrap it in a `ChunkContextualizer` class
so it can be plugged into `build_index()` (§1.8) without dragging a
free helper through the rag namespace:

```python
class ChunkContextualizer:
    """Run once during build_index(); cached by chunk_sha."""

    PROMPT = (
        "You will be given the full file and one chunk of it. "
        "Write a short (≤80 tokens) standalone description so a search engine "
        "can match queries to this chunk. Mention the file's purpose, the "
        "symbol's role, and any non-obvious conventions. Do not quote the chunk.\n\n"
        '<file path="{path}">\n{file}\n</file>\n'
        '<chunk lines="{a}-{b}">\n{chunk}\n</chunk>\n\nContext:'
    )

    def __init__(self, llm, cache):
        self._llm, self._cache = llm, cache

    def run(self, rec, file_text: str) -> str:
        if (ctx := self._cache.get(rec["chunk_sha"])) is not None:
            return ctx
        ctx = self._llm(
            self.PROMPT.format(path=rec["path"], file=file_text,
                               a=rec["start_line"], b=rec["end_line"],
                               chunk=rec["content"]),
            max_tokens=120, temperature=0,
        )
        self._cache.put(rec["chunk_sha"], ctx)
        return ctx
```

The context goes into both the **embedding input** and the **BM25
document**. When this is on, the FILE/SYMBOL header from
[§1.5.1](01-code-indexing.md) becomes redundant — keep one or the
other, not both, to avoid prompt bloat. Use prompt caching
([§25](25-prompt-caching.md)) on the file half: a 5,000-line file
embedded once, contextualized for 200 chunks, costs ~1 file-read of
tokens, not 200.

## 2.1 Four parallel retrievers

Each retriever returns a **ranked list** of chunk IDs (no scores
needed — RRF only uses ranks). Run all three concurrently to hide
latency.

### 2.1.1 Dense retriever (vector store)

Uses the injected `VectorStore` from [§1.7](01-code-indexing.md) — the
default is `NumpyCosineStore` (free, custom cosine model over a
L2-normalised NumPy matrix). The query is embedded with the **same
model** the index was built with (read it from `store.meta.embed_model`
to avoid silent dim mismatches; defaults to MiniLM-L6-v2 384 dim).

```python
class DenseRetriever:
    """Vector-store ANN over the §1 embeddings."""

    name = "dense"

    def __init__(self, embedder: Embedder, store: VectorStore) -> None:
        self._emb = embedder
        self._vs  = store

    def run(self, query: str, k: int) -> list[Hit]:
        vecs = self._emb.embed([query])
        if not vecs:
            return []
        rows = self._vs.search(vecs[0], k=k)
        out: list[Hit] = []
        for rank, (doc_id, score) in enumerate(rows):
            meta = _MetaAdapter.store_meta(self._vs, doc_id)
            if meta is None:
                continue
            out.append(_MetaAdapter.to_hit(doc_id, meta, score=score,
                                           source=self.name, rank=rank))
        return out
```

The default `NumpyCosineStore.search()` does one `(N, D) @ (D,)` matmul
over the normalised matrix and an `argpartition` for top-k — pure NumPy,
no service, no API key. Swap to Chroma / FAISS / Qdrant only when the
corpus exceeds a few hundred thousand chunks (see §1.7).

### 2.1.2 Sparse retriever (real BM25)

Uses the injected `BM25Index` from [§1.6](01-code-indexing.md) — the
default is `FastembedBM25Index` (free, `fastembed` + `Qdrant/bm25`),
with `RankBM25Index` (pure-Python `rank_bm25`) as the zero-extra-dep
alternative. Both expose the same `.search(query_text, k)` interface so
this retriever is backend-agnostic.

Critical for exact symbol names, error strings, rare identifiers — the
things dense embeddings *systematically miss*.

```python
class BM25Retriever:
    """Backend-agnostic sparse retrieval; default = FastembedBM25Index."""

    name = "bm25"

    def __init__(self, bm25: BM25Index, store: VectorStore | None = None,
                 stopwords: Iterable[str] = ()) -> None:
        self._bm25 = bm25
        self._vs   = store
        self._stop = tuple(stopwords)

    def run(self, query: str, k: int) -> list[Hit]:
        cleaned = self.clean_query(query, self._stop) if self._stop else query
        rows = self._bm25.search(cleaned, k=k)
        out: list[Hit] = []
        for rank, (doc_id, score) in enumerate(rows):
            meta = _MetaAdapter.store_meta(self._vs, doc_id) if self._vs else None
            if meta is None:
                # BM25-only hits keep just their id; fusion still ranks them.
                out.append(Hit(id=doc_id, path="", span=(0, 0),
                               score=float(score), source=self.name, rank=rank))
                continue
            out.append(_MetaAdapter.to_hit(doc_id, meta, score=score,
                                           source=self.name, rank=rank))
        return out

    @staticmethod
    def clean_query(query: str, stopwords: Iterable[str]) -> str:
        """Drop stopwords for sparse retrieval; never return an empty string."""
        stop = {w.lower() for w in stopwords}
        keep = [t for t in query.split() if t.lower() not in stop]
        return " ".join(keep) or query
```

### 2.1.3 Symbol retriever (SCIP / SymbolIndex exact match)

When the query contains an identifier (`search_for_images`,
`UserRepo.find_by_id`), an exact symbol lookup beats any embedding.
Uses the `SymbolIndex` from [§3.9](03-ast-parsing.md) (or a SCIP map
from [§1.10](01-code-indexing.md)). Identifier extraction is delegated
to the shared `IdentifierExtractor` class so the same regex powers
`QueryRewriter.run()`'s HyDE auto-engage and `GraphExpander`'s 1-hop
lookup.

```python
class SymbolRetriever:
    """Exact-name lookup over a SymbolIndex / SCIP / dict backend."""

    name = "symbol"

    def __init__(self, symbol_index: Any) -> None:
        self._idx = symbol_index

    def run(self, query: str, k: int) -> list[Hit]:
        if self._idx is None:
            return []
        names = IdentifierExtractor.extract(query)   # CamelCase / snake ≥ 3–4 chars
        if not names:
            return []
        out, rank = [], 0
        for n in names:
            for sym in self._lookup(n):
                if rank >= k:
                    break
                out.append(self._sym_to_hit(sym, rank))
                rank += 1
            if rank >= k:
                break
        return out
```

### 2.1.4 Run all retrievers in parallel

The `RagPipeline` itself owns the fan-out — retrievers stay
single-threaded and unaware of each other. Every retriever implements
the same one-method `Retriever` protocol so the pipeline iterates a
homogeneous list:

```python
class Retriever(Protocol):
    name: str
    def run(self, query: str, k: int) -> list[Hit]: ...

# Inside RagPipeline._retrieve_many():
with ThreadPoolExecutor(max_workers=min(8, len(jobs))) as ex:
    futures = [ex.submit(r.run, q, ks.get(r.name, self._cfg.k_dense))
               for (r, q, _k) in jobs]
    return [f.result() for f in futures]
```

### 2.1.5 Last-resort ripgrep fallback

If all three retrievers return zero hits (rare, but happens on
rare-token queries against a freshly-cloned repo whose index hasn't
finished building), fall back to a literal `ripgrep` over the working
tree. Slow (~100 ms per million LOC) but never empty.

```python
class RipgrepRetriever:
    """Last-resort literal-string search; silently no-ops when ``rg`` is missing."""

    name = "rg"

    def __init__(self, repo_path: str | Path = ".") -> None:
        self._repo = str(repo_path)
        self._has_rg = shutil.which("rg") is not None

    def run(self, query: str, k: int) -> list[Hit]:
        q = query.strip()
        if not q or not self._has_rg:
            return []
        try:
            proc = subprocess.run(
                ["rg", "--json", "-n", "-S", "--max-count", "3",
                 "--max-columns", "400", q, self._repo],
                capture_output=True, text=True, timeout=10,
            )
        except (subprocess.TimeoutExpired, OSError):
            return []
        out, rank = [], 0
        for line in proc.stdout.splitlines():
            if rank >= k:
                break
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("type") != "match":
                continue
            data = ev.get("data") or {}
            path = (data.get("path") or {}).get("text", "")
            ln   = data.get("line_number", 0)
            text = (data.get("lines") or {}).get("text", "")
            if not path or not ln:
                continue
            out.append(Hit(id=f"rg::{path}::{ln}", path=path,
                           span=(int(ln), int(ln)), text=text.rstrip("\n"),
                           score=1.0, kind="code", source=self.name, rank=rank))
            rank += 1
        return out
```

### 2.1.6 ColBERT / late-interaction (alternative architecture)

For teams willing to spend more compute at index time, **ColBERT v2 /
PLAID** (multi-vector "late interaction") routinely beats single-vector
retrieval + cross-encoder rerank on long-tail queries — it stores one
vector per token rather than per chunk. Trade-offs: index size 5–10×,
query latency ~3×. If you adopt it, you can usually drop the separate
reranker. Use [`stanford-futuredata/ColBERT`](https://github.com/stanford-futuredata/ColBERT)
or `RAGatouille`. Default plan still recommends single-vector +
cross-encoder; ColBERT is the next upgrade path.

### 2.1.7 Query cleaning for BM25

BM25 is hurt by stopwords like "how", "do", "I", "the". Strip them
before tokenising. Keep them for the dense path (modern embedders
handle natural language fine). The strip lives as a static method on
`BM25Retriever` so there is no free helper to drift out of sync:

```python
STOP = ("how", "do", "does", "i", "the", "a", "an", "is", "are",
        "what", "where", "when", "why", "can", "please", "show", "me")

bm25_retriever = BM25Retriever(bm25_index, store, stopwords=STOP)
# Inside .run() it calls:
#   cleaned = self.clean_query(query, self._stop)
# clean_query is `@staticmethod`, also reusable from tests.
```

## 2.2 Reciprocal Rank Fusion (RRF)

Replaces the old `alpha * dense + (1-alpha) * sparse` weighted sum.
RRF is **scale-invariant**, has no per-corpus tuning, and has been the
default fusion algorithm in Elasticsearch, OpenSearch, Vespa, and
Weaviate for the same reason: it just works.

$$
\mathrm{RRF}(d) = \sum_{r \in R} \frac{1}{k + \mathrm{rank}_r(d)}
$$

where $k = 60$ (the original Cormack/Clarke/Buettcher constant) and
$R$ is the set of retrievers. The fusion lives on `RrfFuser.run()` and
the post-rerank multiplicative boosts (§2.8) on the same class as the
`apply_boosts` static method — keeping rank-merge and score-shaping in
one place keeps the pipeline call-site tiny.

```python
class RrfFuser:
    """Merge ranked lists by RRF and (optionally) apply post-rerank boosts."""

    def __init__(self, k: int = 60) -> None:
        self.k = k

    def run(self, ranked_lists: list[list[Hit]]) -> list[Hit]:
        scores: dict[str, float] = {}
        keep:   dict[str, Hit]   = {}
        for lst in ranked_lists:
            for rank, hit in enumerate(lst):
                kid = hit.id or f"{hit.source}::{hit.path}::{hit.start_line}"
                scores[kid] = scores.get(kid, 0.0) + 1.0 / (self.k + rank + 1)
                if kid not in keep:
                    keep[kid] = hit
                elif not keep[kid].text and hit.text:
                    keep[kid] = hit                # prefer the variant with text
        out = list(keep.values())
        for h in out:
            kid = h.id or f"{h.source}::{h.path}::{h.start_line}"
            h.rrf_score = h.score = scores[kid]
        out.sort(key=lambda h: -h.rrf_score)
        for i, h in enumerate(out):
            h.rank = i
        return out
```

For symbol hits, the synthetic `"{source}::{path}::{start_line}"` key
stands in when `Hit.id` is empty, so SCIP / ripgrep rows still fuse
correctly with dense and BM25 hits.

## 2.3 Metadata filters (push-down at query time)

Always filter **before** the reranker — it is the most expensive step.
The `VectorStore.search()` ABC accepts an optional `where: dict`; the
default `NumpyCosineStore` evaluates a small subset (`==`, `$in`,
`$nin`, `$gt`, `$lt`, `$and`, `$or`) by Python-side mask filtering
before the matmul. Cloud backends (Chroma / Qdrant / pgvector) push
the same dict down to native predicates.

`RagPipeline._build_where()` assembles the clause from the request’s
language hint, the `exclude_tests` config flag, and any explicit
`exclude_paths`:

```python
class RagPipeline:
    ...
    def _build_where(self, *, hint_lang: str | None,
                     exclude_tests: bool,
                     exclude_paths: list[str]) -> dict | None:
        clauses: list[dict] = []
        if hint_lang:
            clauses.append({"lang": hint_lang})
        if exclude_tests:
            clauses.append({"path": {"$nin": ["tests/", "test_", "_test."]}})
        if exclude_paths:
            clauses.append({"path": {"$nin": list(exclude_paths)}})
        if not clauses:
            return None
        return clauses[0] if len(clauses) == 1 else {"$and": clauses}
```

Common useful filters:

| Filter | Why |
|---|---|
| `{"lang": "python"}` | User asked a Python question |
| `{"path": {"$in": active_files}}` | "Edit *this* file" loops |
| `{"mtime_ns": {"$gt": last_week_ns}}` | Recent-changes RAG |
| `{"is_test": False}` | Don't show test code as "the implementation" |
| `{"path": {"$nin": ["vendor/", "node_modules/"]}}` | Never retrieve deps |

## 2.4 Cross-encoder reranker (the single biggest quality lift)

Bi-encoders (the embedding model) score query and doc *independently*
— fast but lossy. A **cross-encoder** sees query and doc *together*
and scores them jointly. Reranking the top-50 candidates routinely
moves NDCG@10 by 10–25 points on BEIR. This is the single highest-ROI
change you can make.

### 2.4.1 Model choice

| Model | Notes | Cost |
|---|---|---|
| `BAAI/bge-reranker-v2-m3` | **Default** — best open-source, runs on CPU (slow ~200 ms / 50 docs) or any 4 GB+ GPU | **free** |
| `mixedbread-ai/mxbai-rerank-base-v1` | Open, MIT, smaller / faster than bge | free |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | Tiny (~80 MB), CPU-only fallback when bge is too slow | free |
| `jina-reranker-v2-base-multilingual` | Open, fast | free / self-host |
| `cohere/rerank-3` | SOTA on code (Apr 2025); managed API — opt-in | paid ($2 / 1k searches) |
| `voyage/rerank-2` | Strong on code; managed — opt-in | paid ($0.05 / 1M tokens) |

Default: **`BAAI/bge-reranker-v2-m3`** loaded once via
`sentence-transformers` (`CrossEncoder`) — no API key, runs offline,
cached locally after first download. Tiny-CPU fallback is
`cross-encoder/ms-marco-MiniLM-L-6-v2`. Cohere/Voyage are one-line
opt-in swaps via `[rerank] backend = "cohere" | "voyage"`, wrapped
in `llm_call_resilient` from [§16. Resilience](16-resilience.md).

### 2.4.2 Implementation

A single `CrossEncoderReranker` class owns lazy model loading,
thread-safe init, char truncation, and graceful degradation when
`sentence-transformers` isn't installed:

```python
class CrossEncoderReranker:
    """Score query/doc pairs with a cross-encoder; sort by score.

    Loaded lazily on first call so a pipeline that never exercises
    rerank doesn't pay the model-load cost.
    """

    DEFAULT_MODEL = "BAAI/bge-reranker-v2-m3"
    DOC_CHARS     = 2_000        # ~512 tokens; bge truncates above this anyway

    def __init__(self, model: str = DEFAULT_MODEL, *, batch_size: int = 32) -> None:
        self.model_name = model
        self.batch_size = batch_size
        self._model: Any = None
        self._lock = threading.Lock()
        self._failed = False

    def is_available(self) -> bool:
        return _HAS_CE and not self._failed

    def run(self, query: str, candidates: list[Hit], top_n: int = 20) -> list[Hit]:
        if not candidates or top_n <= 0:
            return list(candidates)[:top_n]
        if not self.is_available() or not query.strip():
            return list(candidates)[:top_n]
        ce = self._ensure_model()
        if ce is None:
            return list(candidates)[:top_n]
        pairs = [(query, self._truncate(c.text or "")) for c in candidates]
        try:
            scores = ce.predict(pairs, batch_size=self.batch_size,
                                show_progress_bar=False)
        except Exception:
            self._failed = True
            return list(candidates)[:top_n]
        out = list(candidates)
        for c, s in zip(out, scores):
            c.rerank_score = float(s)
        out.sort(key=lambda h: -h.rerank_score)
        for i, h in enumerate(out):
            h.rank = i
        return out[:top_n]

    @classmethod
    def _truncate(cls, text: str, n: int | None = None) -> str:
        n = n if n is not None else cls.DOC_CHARS
        return text if len(text) <= n else text[:n]
```

Opt-in managed reranker (Cohere / Voyage) is a drop-in subclass kept
behind `[rerank] backend = "cohere"` — see [§16](16-resilience.md) for
the resilient wrapper that falls back to RRF order on outage.

### 2.4.3 Adaptive k from the score gap

Fixed `top_k = 8` is wasteful on easy queries (one chunk is enough) and
stingy on hard ones (the answer is spread over six files). Use the
rerank-score gap as a cheap signal. The picker lives as a static method
on the same class so callers never reach for a free helper:

```python
class CrossEncoderReranker:
    ...
    @staticmethod
    def adaptive_k(reranked: list[Hit], *, k_min: int = 3, k_max: int = 12,
                   drop_ratio: float = 0.5) -> int:
        if not reranked:
            return 0
        top = reranked[0].rerank_score or reranked[0].score
        if not top:
            return min(k_min, len(reranked))
        threshold = top * drop_ratio
        for i, r in enumerate(reranked):
            cur = r.rerank_score or r.score
            if cur < threshold:
                return max(k_min, min(i, k_max))
        return min(len(reranked), k_max)
```

## 2.5 MMR diversity

Top-k by score alone returns near-duplicates ("the same function in
five files"). Maximal Marginal Relevance trades a little relevance for
a lot of coverage:

$$
\mathrm{MMR} = \arg\max_{d \in C \setminus S}\;\bigl[\;\lambda\, \mathrm{rel}(d, q) - (1-\lambda)\, \max_{s \in S} \mathrm{sim}(d, s)\;\bigr]
$$

`MmrDiversifier` runs the vector-aware variant when an embedder is
available and `numpy` is importable; otherwise it transparently falls
back to **path-MMR** (no two adjacent picks from the same file). Both
implementations live as methods on the class so there is no free helper
to drift out of sync:

```python
class MmrDiversifier:
    """Vector-aware when an embedder is available, else path-MMR."""

    def __init__(self, lam: float = 0.5, embedder: Any = None) -> None:
        self.lam = lam
        self._emb = embedder

    def run(self, query: str, hits: list[Hit], *, k: int) -> list[Hit]:
        if not hits or k <= 0:
            return []
        if self._emb is None or not _HAS_NP:
            return self.path_mmr(hits, k=k)
        try:
            qvec  = self._emb.embed([query])[0]
            cvecs = self._emb.embed([h.text or h.path or h.id for h in hits])
        except Exception:
            return self.path_mmr(hits, k=k)
        return self._vector_mmr(qvec, hits, cvecs, k=k, lam=self.lam)

    @staticmethod
    def path_mmr(candidates: list[Hit], *, k: int) -> list[Hit]:
        """Top-k with no two adjacent picks from the same file."""
        if not candidates or k <= 0:
            return []
        out, used, pool = [], {}, list(candidates)
        while pool and len(out) < k:
            best = min(range(len(pool)),
                       key=lambda i: (used.get(pool[i].path, 0), pool[i].rank))
            h = pool.pop(best)
            out.append(h)
            used[h.path] = used.get(h.path, 0) + 1
        return out
```
## 2.6 HyDE — Hypothetical Document Embeddings

For *vague* queries ("how does login work?"), the user's words don't
match the code's words. Ask the LLM to **hallucinate** what the answer
*would* look like, then search with the embedding of that hallucinated
answer. Costs 1 cheap LLM call, lifts recall meaningfully on
underspecified queries.

HyDE lives as a method on `QueryRewriter` (alongside `condense` and
`decompose`) so all three rewrite modes share the same LLM-dispatch
shim and graceful no-LLM fallback. `QueryRewriter.run()` auto-engages
HyDE only when the query has **no identifiers** (`IdentifierExtractor.
has_any(q) is False`) — otherwise it just adds latency.

```python
class QueryRewriter:
    HYDE_PROMPT = (
        "Write a short (≤8 lines) imaginary code snippet or docstring "
        "that would perfectly answer this question. Do not explain.\n\n"
        "Question: {q}\n\nImaginary snippet:"
    )

    def hyde(self, query: str) -> str:
        if self._llm is None:
            return query
        fake = self.call_llm(self._llm, self.HYDE_PROMPT.format(q=query),
                             max_tokens=200, temperature=0.2).strip()
        return f"{query}\n\n{fake}" if fake else query
```

## 2.7 Query rewriting / decomposition

For multi-hop ("why does the login page redirect to /onboarding for
new users?") split into atomic queries, retrieve for each, fuse. Same
`QueryRewriter` class — different method:

```python
class QueryRewriter:
    DECOMPOSE_PROMPT = (
        "Split this question into 1–4 atomic search queries. "
        "Return one per line, no numbering.\n\nQuestion: {q}"
    )

    def decompose(self, query: str) -> list[str]:
        """Split into 1–4 atomic queries; always at least the original."""
        if self._llm is None:
            return [query]
        raw = self.call_llm(self._llm,
                            self.DECOMPOSE_PROMPT.format(q=query),
                            max_tokens=200)
        qs = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        return qs[:4] or [query]
```

### 2.7.1 Conversation-aware rewriting (resolve pronouns)

*"Now make **it** async"* is unsearchable on its own. Rewrite the
turn into a standalone query using the last few messages from
[§5. Memory](05-memory.md) and any active-file context. This is the
single most important fix once the agent goes multi-turn.

```python
class QueryRewriter:
    CONDENSE_PROMPT = (
        "Rewrite the user's latest question as a standalone search query, "
        "resolving pronouns and \"it/that/this\" using the chat history "
        "and the file the user has open. Do not answer.\n\n"
        "Active file: {active}\n"
        "Chat history (most recent last):\n{history}\n\n"
        "Latest question: {q}\n\n"
        "Standalone query:"
    )

    def condense(self, query: str, history: list[dict],
                 active_file: str | None) -> str:
        if not history and not active_file:
            return query
        if self._llm is None:
            return query
        h = "\n".join(
            f"{m.get('role','user')}: {str(m.get('content',''))[:240]}"
            for m in history[-6:]
        )
        out = self.call_llm(
            self._llm,
            self.CONDENSE_PROMPT.format(active=active_file or "-",
                                        history=h, q=query),
            max_tokens=120,
        ).strip()
        return out or query
```

The top-level `QueryRewriter.run()` chains the three modes in the
correct order — condense → (optional) decompose → (optional / auto)
HyDE — so callers only ever say `queries = rewriter.run(q, history,
active_file)`.

## 2.8 Boosts: recency, active-file, path

Apply *after* reranking, *before* the final cut. The boost shaping
lives as a `@staticmethod` on `RrfFuser` (it's the same class that
merges ranks; keeping rank-merge and score-shaping together keeps the
pipeline call-site tiny):

```python
class RrfFuser:
    ...
    @staticmethod
    def apply_boosts(
        hits: list[Hit],
        *,
        active_files: Iterable[str] = (),
        half_life_days:    float = 14.0,
        active_file_boost: float = 1.5,
        symbol_exact_boost: float = 1.3,
        now_ns: int | None = None,
    ) -> list[Hit]:
        active = set(active_files)
        now = now_ns or time.time_ns()
        half = max(1.0, half_life_days * 86_400 * 1e9)
        for h in hits:
            boost = 1.0
            if h.path and h.path in active:
                boost *= active_file_boost
            if h.symbol_exact:
                boost *= symbol_exact_boost
            if h.mtime_ns:
                age = max(0, now - h.mtime_ns)
                boost *= 0.5 ** (age / half) * 0.2 + 0.8   # max +20% for fresh
            base = h.rerank_score if h.rerank_score else h.rrf_score
            if not base:
                base = h.score
            h.final_score = base * boost
        hits.sort(key=lambda h: -h.final_score)
        return hits
```

## 2.9 Parent-context expansion

A 30-line chunk often loses the function signature or the imports.
After ranking, expand each surviving chunk by ±N neighbouring lines
from disk (cheap — no extra LLM call). The shaper lives as a
`@staticmethod` on `ContextPacker` since it runs immediately before the
budget walk:

```python
class ContextPacker:
    ...
    @staticmethod
    def expand(hit: Hit, *, repo_root: Path | str = ".",
               pad: int = 8, max_lines: int = 200) -> Hit:
        if not hit.path:
            return hit
        path = Path(repo_root) / hit.path
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return hit
        s = max(0, hit.start_line - 1 - pad)
        e = min(len(lines), hit.end_line + pad)
        if e - s > max_lines:
            e = s + max_lines
        new = Hit(**hit.__dict__)
        new.text = "\n".join(lines[s:e])
        new.span = (s + 1, e)
        return new
```

## 2.9.1 Graph expansion via SCIP / SymbolIndex

The surviving chunks reference symbols (`UserRepo`, `validate_token`)
that are *defined elsewhere*. Pull those definitions into the context
so the LLM doesn't have to guess their signatures. This is what makes
Cody's *graph context* feel magic. Identifier extraction is delegated
to the shared `IdentifierExtractor` (same regex as `SymbolRetriever`)
so the two stages can never disagree.

```python
class GraphExpander:
    """Wrap a SymbolIndex / SCIP map and emit defs as extra Hit rows."""

    def __init__(self, symbol_index: Any) -> None:
        self._idx = symbol_index

    def run(self, hits: list[Hit], *, per_chunk: int = 3,
            max_extra: int = 8) -> list[Hit]:
        if self._idx is None or not hits:
            return list(hits)
        seen = {h.id for h in hits}
        extras: list[Hit] = []
        for h in hits:
            if len(extras) >= max_extra:
                break
            idents = set(IdentifierExtractor.extract(h.text or "")) - {h.symbol or ""}
            added = 0
            for ident in idents:
                if added >= per_chunk or len(extras) >= max_extra:
                    break
                for hit in self._defs_for(ident):
                    if hit.id in seen:
                        continue
                    extras.append(hit)
                    seen.add(hit.id)
                    added += 1
                    if added >= per_chunk:
                        break
        return list(hits) + extras
```

## 2.9.2 Citation highlighting

Mark which lines of the retrieved chunk actually matched the query —
the LLM follows highlighted regions much more reliably than wading
through a 200-line block. Cheap to compute (substring + token
overlap), no extra API call. Lives next to `expand` on `ContextPacker`
so the pipeline can chain `ContextPacker.highlight(ContextPacker.
expand(h, ...), q)` without importing helpers:

```python
class ContextPacker:
    ...
    @staticmethod
    def highlight(hit: Hit, query: str) -> Hit:
        terms = {t.lower() for t in re.findall(r"\w{3,}", query)}
        if not terms:
            return hit
        out: list[str] = []
        for ln in hit.text.splitlines():
            low = ln.lower()
            out.append(("►  " + ln) if any(t in low for t in terms)
                       else ("   " + ln))
        new = Hit(**hit.__dict__)
        new.text = "\n".join(out)
        new.highlight = "►"
        return new
```

## 2.10 Token-budgeted context assembly

Never send "k=8 chunks" blindly — send "as many chunks as fit in
B tokens, biggest-bang-per-token first". The default token counter
is a free, zero-dep heuristic (~4 chars per token, calibrated against
cl100k) exposed as `ContextPacker.ntoks`; paid `tiktoken` is an opt-in
upgrade via [§10](10-context-budgeting.md) when exact accounting is
required for billing.

```python
class ContextPacker:
    """Pack ranked Hit blocks into a token budget."""

    def __init__(self, budget_tokens: int = 6_000) -> None:
        self.budget = max(1, budget_tokens)

    def run(self, hits: list[Hit]) -> tuple[list[Hit], str]:
        kept, parts, used = [], [], 0
        for h in hits:
            block = self._format(h)
            cost = self.ntoks(block)
            if used + cost > self.budget:
                continue                       # skip, try next (smaller) chunk
            kept.append(h); parts.append(block); used += cost
        return kept, "\n".join(parts)

    @staticmethod
    def ntoks(s: str) -> int:
        """4-chars-per-token heuristic; deliberately a slight over-estimate."""
        return max(1, len(s) // 4)

    @staticmethod
    def _format(h: Hit) -> str:
        score = h.final_score or h.rerank_score or h.rrf_score or h.score
        a, b = h.span if h.span else (0, 0)
        return (f"# {h.path}:{a}-{b}  (score={score:.3f})\n"
                f"```{h.lang}\n{h.text}\n```")
```

## 2.10.1 CRAG — corrective re-query

*Corrective RAG* (Yan et al. 2024): after retrieval, ask the
reranker (or a small LLM judge) whether the top result actually
answers the query. If the top score is below threshold τ, rewrite
the query and retrieve once more. `CragGate` enforces the **single**
retry budget so the loop can never recurse, and reuses
`QueryRewriter.call_llm` for graceful no-LLM behaviour:

```python
class CragGate:
    """Decide whether the current top hit is good enough."""

    REWRITE_PROMPT = (
        "The previous search did not find a relevant answer. "
        "Rewrite the query to be more specific (add likely identifiers, "
        "file-path hints, error strings). Return one line.\n\n"
        "Original: {q}\nNew query:"
    )

    def __init__(self, threshold: float = 0.30) -> None:
        self.threshold = threshold

    def needs_escalation(self, hits: list[Hit]) -> bool:
        if not hits:
            return True
        top = hits[0]
        score = top.rerank_score or top.final_score or top.rrf_score or top.score
        return score < self.threshold

    def rewrite(self, query: str, llm: Any = None) -> str | None:
        if llm is None:
            return None
        out = QueryRewriter.call_llm(llm, self.REWRITE_PROMPT.format(q=query),
                                     max_tokens=80, temperature=0.0).strip()
        return out or None
```

## 2.11 Query-embedding cache + result cache

Two caches with very different lifetimes:

* **Embedding cache** — keyed by `sha1(query|model)`, value is the
  dense vector. Lives forever; embeddings are deterministic.
* **Result cache** — keyed by `sha1(query|head|version|flags)`. Short
  TTL because the index changes underneath it.

Both share a tiny `_SqliteCache` base class for the WAL bootstrap—
the only "helper" left after the OOP cleanup is the private base, not
a free `_connect` function:

```python
class _SqliteCache:
    @staticmethod
    def _connect(path: str) -> sqlite3.Connection | None:
        try:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(path, isolation_level=None,
                                   check_same_thread=False)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            return conn
        except sqlite3.Error:
            return None


class QueryEmbedCache(_SqliteCache):
    """sha1(query|model) → float32 vector. Never expires."""

    def __init__(self, path: str = ".agent/qembed.sqlite") -> None:
        self._lock = threading.Lock()
        self._db = self._connect(path)
        if self._db is not None:
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS qe ("
                " key TEXT PRIMARY KEY, vec BLOB NOT NULL)")

    @staticmethod
    def _key(q: str, model: str) -> str:
        return hashlib.sha1(f"{q}|{model}".encode()).hexdigest()

    def get(self, q: str, model: str) -> list[float] | None: ...
    def put(self, q: str, model: str, vec: Iterable[float]) -> None: ...


class QueryCache(_SqliteCache):
    """Final assembled context, keyed by *every* knob that can change it."""

    def __init__(self, path: str = ".agent/qcache.sqlite",
                 ttl_s: int = 3_600) -> None:
        self._lock = threading.Lock()
        self._db = self._connect(path)
        self._ttl = max(1, int(ttl_s))
        if self._db is not None:
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS q ("
                " key TEXT PRIMARY KEY, ts REAL NOT NULL, payload TEXT NOT NULL)")

    def get(self, query: str, *, head: str = "", version: int | str = 0,
            flags: str = "") -> Any | None: ...
    def put(self, query: str, payload: Any, *, head: str = "",
            version: int | str = 0, flags: str = "") -> None: ...
```

## 2.12 The full `RagPipeline.search`

With per-stage **telemetry** built in — without timings you cannot
tell whether a slow query is the embedder, the rerank API, or the
filesystem. A single `RagPipeline.search()` composes every stage from
§2.0–§2.13:

```text
[cache?] → rewrite → fan-out retrieve → RRF → rerank →
[CRAG retry once?] → boosts → recency → MMR → graph →
      expand → highlight → pack → cache.
```

```python
class RagPipeline:
    """Orchestrate every retrieval stage behind a single .search()."""

    def search(
        self,
        query: str,
        k: int = 8,
        *,
        history: list[dict] | None = None,
        active_file: str | None = None,
        active_files: set[str] | None = None,
        return_meta: bool = False,
    ) -> list[Hit] | dict:
        if not query.strip() or k <= 0:
            return [] if not return_meta else {
                "results": [], "context": "", "queries_used": [],
                "timings_ms": {}, "k": 0,
            }
        active_files = set(active_files or ())
        if active_file:
            active_files.add(active_file)
        timings: dict[str, float] = {}
        flags = (f"r={int(bool(self._reranker))},m={int(bool(self._mmr))},"
                 f"g={int(bool(self._graph))},c={int(self._cfg.use_crag)},"
                 f"y={int(self._cfg.use_recency)}")

        # 0. cache hit
        if self._result_cache is not None and not return_meta:
            cached = self._result_cache.get(query, head=self._head,
                                            version=self._version, flags=flags)
            if cached is not None:
                return [Hit(**row) for row in cached][:k]

        # 1. rewrite (condense + decompose? + auto-HyDE)
        with _timer("rewrite", timings):
            queries = self._rewriter.run(query, history, active_file)

        # 2. fan-out retrieve  +  3. fuse
        with _timer("retrieve", timings):
            ranked_lists = self._retrieve_many(queries)
        with _timer("fuse", timings):
            fused = self._fuser.run(ranked_lists)

        # 3a. zero-hit → ripgrep
        if not fused:
            with _timer("rg_fallback", timings):
                fused = self._rg.run(query, max(k, self._cfg.k_rg))

        # 4. rerank (top-k_rerank candidates)
        with _timer("rerank", timings):
            top_for_rerank = fused[: self._cfg.k_rerank]
            reranked = (self._reranker.run(queries[0], top_for_rerank,
                                           top_n=self._cfg.k_rerank)
                        if self._reranker is not None else top_for_rerank)

        # 4a. CRAG: low-confidence → corrective re-query (single shot)
        if self._crag is not None and self._crag.needs_escalation(reranked):
            with _timer("crag", timings):
                rq = self._crag.rewrite(queries[0], self._llm)
                if rq:
                    extra = self._fuser.run(self._retrieve_many([rq]))
                    pool  = self._merge_unique(reranked, extra)
                    reranked = (self._reranker.run(rq, pool[: self._cfg.k_rerank],
                                                   top_n=self._cfg.k_rerank)
                                if self._reranker is not None else pool)
                    queries.append(rq)

        # 5. boost (active-file / symbol-exact / mtime decay)
        boosted = RrfFuser.apply_boosts(
            reranked,
            active_files=active_files,
            half_life_days=self._cfg.half_life_days,
            active_file_boost=self._cfg.active_file_boost,
            symbol_exact_boost=self._cfg.symbol_exact_boost,
        )

        # 6. recency (git mtime)
        if self._recency is not None:
            boosted = self._recency.run(boosted)

        # 7. MMR diversify
        if self._mmr is not None:
            with _timer("mmr", timings):
                boosted = self._mmr.run(queries[0], boosted,
                                        k=max(k, self._cfg.k_final) * 2)

        # 8. graph expansion (1-hop SCIP / SymbolIndex defs)
        if self._graph is not None:
            with _timer("graph", timings):
                boosted = self._graph.run(boosted)

        # 9. adaptive-k clip
        if k <= 0:
            k = CrossEncoderReranker.adaptive_k(
                boosted, k_min=3, k_max=self._cfg.k_final)

        # 10. parent-context expand + citation highlight
        with _timer("expand", timings):
            expanded = [
                ContextPacker.highlight(
                    ContextPacker.expand(h, repo_root=self._repo,
                                         pad=self._cfg.expand_pad,
                                         max_lines=self._cfg.expand_max_lines),
                    queries[0],
                )
                for h in boosted[: max(k, self._cfg.k_final) * 2]
            ]

        # 11. pack to budget
        with _timer("pack", timings):
            kept, ctx = self._packer.run(expanded)
        kept = kept[:k] if k else kept

        # 12. write-through cache
        if self._result_cache is not None and not return_meta:
            try:
                self._result_cache.put(
                    query, [self._hit_to_dict(h) for h in kept],
                    head=self._head, version=self._version, flags=flags,
                )
            except Exception:
                pass

        if not return_meta:
            return kept
        return {"results": kept, "context": ctx, "queries_used": queries,
                "timings_ms": timings, "k": len(kept)}
```

## 2.14 Evaluation — don't fly blind

Without an eval set you cannot tell whether a change helped. Maintain
a small JSONL of `(query, list_of_correct_paths)` and run it on every
retriever change. See [appendix/eval-sets.md](../docs/plan/appendix/eval-sets.md).

```python
def recall_at_k(pipeline: RagPipeline, eval_set, k: int = 10) -> float:
    hits = 0
    for ex in eval_set:
        results = pipeline.search(ex["query"], k=k)
        got = {h.path for h in results}
        if got & set(ex["gold_paths"]):
            hits += 1
    return hits / len(eval_set)


def mrr(pipeline: RagPipeline, eval_set, k: int = 10) -> float:
    s = 0.0
    for ex in eval_set:
        results = pipeline.search(ex["query"], k=k)
        gold = set(ex["gold_paths"])
        for i, h in enumerate(results):
            if h.path in gold:
                s += 1 / (i + 1)
                break
    return s / len(eval_set)
```

Track Recall@10, MRR@10, and **NDCG@10**. Anything below ~0.7 Recall@10
on a non-trivial eval set means retrieval is the bottleneck — fix it
before tuning prompts.

## Pitfalls

```text
- Weighted-sum fusion (alpha) is per-corpus tuning hell  → use RRF
- Linear cosine over a Python list                       → use NumpyCosineStore (§1.7) — free default, vectorised matmul
- Dense-only retrieval misses exact symbols              → always run BM25 + SCIP too
- No reranker                                            → 10–25 NDCG points left on the table
- Same file dominates top-k                              → MMR or per-file cap
- Reranking before metadata filtering                    → 10× the cost for the same quality
- Query embedded with a different model than the index   → silent zero-recall; pin from manifest
- HyDE on every query                                    → 2× latency for no gain on identifier queries
- No query cache                                         → repeated identical queries hit the API again
- Re-embedding the same query each turn                  → QueryEmbedCache (deterministic)
- Stale index after edits                                → call reindex_changed() before searching
- Test files outranking real implementation              → exclude_tests=True by default, opt-in test mode
- Vendored / node_modules in results                     → blacklist at index time AND query time
- Showing the model 30 lines without the def line above  → parent-context expansion (±8 lines)
- "k=8 chunks" without token accounting                  → pack to a budget, not a count
- Fixed k for every query                                → adaptive_k from rerank-score gap
- No eval set                                            → you cannot tell if changes help; build one early
- Cross-encoder API outage crashes the agent             → wrap rerank in llm_call_resilient (§16)
- Reranker silently truncates long chunks                → CrossEncoderReranker._truncate to 512 tokens first
- Retrievers run sequentially                            → RagPipeline._retrieve_many fans out to a ThreadPoolExecutor
- Symbol search ignores definitions vs references        → filter by SCIP SymbolRole.Definition
- Score scales differ across retrievers                  → another reason RRF wins
- Returning chunks without (path, start_line, end_line)  → patcher (§4) cannot target edits
- No language hint                                       → mixed-lang repos return wrong-language hits
- Multi-turn pronouns ("make it async")                  → QueryRewriter.condense() with chat history + active file
- Stopwords poison BM25 ("how do I…")                    → BM25Retriever.clean_query() for the sparse path only
- Zero-hit query crashes the pipeline                    → RipgrepRetriever fallback over the worktree
- Top result is wrong but pipeline still ships it        → CragGate self-judge + 1 corrective re-query
- LLM has to guess called-symbol signatures              → GraphExpander pulls SCIP / SymbolIndex defs
- LLM ignores the right line in a 200-line block         → ContextPacker.highlight marks matched lines
- Slow query, no idea which stage                        → per-stage timings in the response
- Index built without contextual augmentation            → §2.0 cuts retrieval failure ~49%
- Single-vector retrieval still leaves quality on table  → ColBERT v2 / PLAID is the next upgrade
- User said "don't search vendor/" but it shows anyway   → exclude_paths in the where clause
- Query cache returns stale results after `flags` change → key cache by flags too, not just (q, head)
```

## Output shape

```python
{
    "results": [
        {
            "chunk_id": "a3f1c…::src/image_search.py::3",
            "path": "src/image_search.py",
            "start_line": 33,                 # already expanded ±8
            "end_line": 100,
            "lang": "python",
            "symbol": "search_for_images",
            "symbol_exact": True,
            "content": "...",
            "rrf_score":    0.0421,
            "rerank_score": 0.987,
            "final_score":  1.539,            # after recency / active-file boosts
            "mtime_ns": 1746384921123456789,
        },
        ...
    ],
    "context": "# src/image_search.py:33-100  (score=1.539)\n```python\n►  def search_for_images(...):\n   ...\n```\n\n# ...",
    "queries_used": [
        "where is search_for_images defined?",         # condensed standalone
        "search_for_images definition site src/",       # CRAG retry (if used)
    ],
    "timings_ms": {
        "condense": 42.1, "hyde": 0.0, "retrieve": 88.7,
        "rerank": 312.5, "crag": 0.0, "graph": 11.2,
    },
    "k": 6,                                             # adaptive
}
```

## 2.13 Recency boost for recently-edited code

A coding agent's queries are usually **about code the user just
touched**. Cosine similarity has no notion of "this file was edited
10 minutes ago"; without help, a query about a brand-new function
battles a 3-year-old similarly-named one for the top slot.

`RecencyBoost` walks `git log --name-only` once per HEAD, caches the
resulting `path → unix-ts` map, and applies an exponential-decay bump
to `Hit.final_score`. Both the `git` shell-out and the file-time scan
live as static / classmethod methods on the class — there is no free
`git_recent_files()` helper to drift out of sync:

```python
class RecencyBoost:
    """Cache-the-walk-once class: one git log per HEAD per process."""

    def __init__(
        self,
        repo: str | Path = ".",
        *,
        half_life_days: float = 7.0,
        max_boost: float = 0.15,
        enabled: bool = True,
    ) -> None:
        self.repo = str(repo)
        self.half_life_days = half_life_days
        self.max_boost = max_boost
        self.enabled = enabled
        self._cache: dict[str, int] = {}
        self._head: str = ""
        self._lock = threading.Lock()

    def run(self, hits: list[Hit]) -> list[Hit]:
        if not self.enabled or not hits:
            return hits
        recent = self._refresh()
        if not recent:
            return hits
        now = time.time()
        decay = math.log(2) / max(self.half_life_days * 86_400, 1.0)
        for h in hits:
            ts = recent.get(h.path)
            if ts is None:
                continue
            age = max(now - ts, 0)
            bump = self.max_boost * math.exp(-decay * age)
            base = h.final_score or h.rerank_score or h.rrf_score or h.score or 1.0
            h.final_score = base + bump
            if not h.mtime_ns:
                h.mtime_ns = int(ts * 1e9)
        hits.sort(key=lambda h: -h.final_score)
        return hits

    @classmethod
    def git_recent_files(cls, repo: str | Path, *,
                         since_days: int = 30) -> dict[str, int]:
        """Return path → unix-ts of the most recent commit touching it."""
        out = cls._git(repo, ["log", f"--since={since_days}.days.ago",
                              "--name-only", "--pretty=format:%ct"])
        last: dict[str, int] = {}
        cur_ts = 0
        for line in out.splitlines():
            line = line.strip()
            if not line:
                continue
            if line.isdigit():
                cur_ts = int(line)
            elif cur_ts and line not in last:           # git log is reverse-chrono
                last[line] = cur_ts
        return last

    @staticmethod
    def _git(repo: str | Path, args: list[str], *, timeout: int = 5) -> str:
        if not shutil.which("git"):
            return ""
        try:
            proc = subprocess.run(
                ["git", *args], cwd=str(repo),
                capture_output=True, text=True, timeout=timeout,
            )
        except (subprocess.TimeoutExpired, OSError):
            return ""
        return proc.stdout or ""
```

Wired in `RagPipeline.search()` between RRF/rerank and MMR — see
§2.12 above.

> Skip in CI / golden-set evals (deterministic ranking required) by
> constructing the pipeline with `RagConfig(use_recency=False)`.

## Coding steps (class-based reference implementation)

Production retrieval is **eleven cooperating classes** behind a single
`RagPipeline.search(query)` entry point. Each stage from the §2.0–§2.12
flow becomes a class with one `run()` method so it can be swapped,
unit-tested, and instrumented in isolation. The full code for every
class lives in §2.0 – §2.13 above; this section only summarises the
config dataclass, the unified `Hit`, the cheatsheet, and the wiring.

```text
RagPipeline  ──orchestrates──┐
   │                         │
   ├── QueryRewriter         │  condense + HyDE + decompose (§2.6, §2.7, §2.7.1)
   ├── DenseRetriever        │  vector ANN (§2.1.1)
   ├── BM25Retriever         │  sparse keyword (§2.1.2)
   ├── SymbolRetriever       │  exact name → symbols (§2.1.3)
   ├── RipgrepRetriever      │  literal-string fallback (§2.1.5)
   ├── RrfFuser              │  RRF + apply_boosts (§2.2 + §2.8)
   ├── CrossEncoderReranker  │  bge-reranker + adaptive_k (§2.4)
   ├── MmrDiversifier        │  vector / path-MMR (§2.5)
   ├── GraphExpander         │  1-hop SymbolIndex / SCIP defs (§2.9.1)
   ├── ContextPacker         │  expand + highlight + token budget (§2.9, §2.9.2, §2.10)
   ├── QueryCache            │  flag-keyed result cache (§2.11)
   ├── QueryEmbedCache       │  query-embedding cache (§2.11)
   ├── CragGate              │  low-confidence escalation (§2.10.1)
   ├── RecencyBoost          │  git-mtime decay (§2.13)
   └── IdentifierExtractor   │  shared symbol-name regex (rag/text.py)
```

### Step 0 — config + result dataclass

```python
from dataclasses import dataclass, field

@dataclass
class RagConfig:
    # candidate pool sizes
    k_dense:    int   = 30
    k_sparse:   int   = 30
    k_symbol:   int   = 20
    k_rg:       int   = 30
    k_rerank:   int   = 50         # candidates fed to reranker
    k_final:    int   = 8          # adaptive ceiling
    # fusion / mmr
    rrf_k:      int   = 60
    mmr_lambda: float = 0.5
    # feature flags
    use_hyde:    bool = True
    use_rewrite: bool = False
    use_rerank:  bool = True
    use_mmr:     bool = True
    use_graph:   bool = True
    use_recency: bool = True
    use_crag:    bool = True
    # boosts
    half_life_days:     float = 14.0
    active_file_boost:  float = 1.5
    symbol_exact_boost: float = 1.3
    recency_half_life_days: float = 7.0
    recency_max_boost:      float = 0.15
    # packer / expansion
    token_budget:     int = 6000
    expand_pad:       int = 8
    expand_max_lines: int = 200
    # caches
    cache_path:       str = ".agent/qcache.sqlite"
    embed_cache_path: str = ".agent/qembed.sqlite"
    cache_ttl_s:      int = 3600
    # other
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    crag_threshold: float = 0.30
    bm25_stopwords: tuple[str, ...] = ()


@dataclass
class Hit:
    id:           str         = ""
    path:         str         = ""
    span:         tuple[int, int] = (0, 0)
    text:         str         = ""
    score:        float       = 0.0
    rrf_score:    float       = 0.0
    rerank_score: float       = 0.0
    final_score:  float       = 0.0
    kind:         str         = "code"
    lang:         str         = ""
    symbol:       str | None  = None
    symbol_exact: bool        = False
    source:       str         = ""        # "dense"|"bm25"|"symbol"|"rg"|"graph"
    rank:         int         = 0
    mtime_ns:     int         = 0
    highlight:    str | None  = None
    graph_pulled: bool        = False

    @property
    def start_line(self) -> int: return self.span[0] if self.span else 0
    @property
    def end_line(self)   -> int: return self.span[1] if self.span else 0
```

### Steps 1–7 — every stage class

Each stage class is shown in full inside its corresponding §2.x
section above; this section is just the index back to the canonical
source so the cheatsheet stays compact.

| Step | Class                            | Defined in        |
|------|----------------------------------|-------------------|
| 1    | `Retriever` Protocol + `DenseRetriever` / `BM25Retriever` / `SymbolRetriever` / `RipgrepRetriever` | §2.1.1 – §2.1.5 |
| 2a   | `RrfFuser` (RRF + `apply_boosts`) | §2.2 + §2.8       |
| 2b   | `CrossEncoderReranker` (+ `adaptive_k` static) | §2.4.2 + §2.4.3 |
| 2c   | `MmrDiversifier` (vector + `path_mmr` static) | §2.5            |
| 3    | `QueryRewriter` (`condense` / `hyde` / `decompose` / `call_llm`) | §2.6, §2.7, §2.7.1 |
| 4a   | `GraphExpander`                  | §2.9.1            |
| 4b   | `RecencyBoost`                   | §2.13             |
| 5    | `ContextPacker` (+ `expand` / `highlight` / `ntoks` statics) | §2.9, §2.9.2, §2.10 |
| 6a   | `QueryCache`, `QueryEmbedCache` (`_SqliteCache` base) | §2.11   |
| 6b   | `CragGate`                       | §2.10.1           |
| 7    | `RagPipeline.search()` orchestrator | §2.12          |
| —    | `IdentifierExtractor` (shared regex) | rag/text.py     |

There are **zero free helper functions** in the public `agent.core.rag`
namespace — every behaviour is a method on the class above. Tests
import the class directly.

### Step 8 — wire it up

Wiring lives in `CLI.__init__` ([README §Final composition](README.md#final-composition-the-wiring))
— there are **no free functions** in the public API (OOP rule #6). The
default wiring is **100% free / offline**: `LocalEmbedder` (MiniLM-L6-v2
384 dim) + `NumpyCosineStore` + `FastembedBM25Index` (`fastembed` +
`Qdrant/bm25`) + `bge-reranker-v2-m3`. No API key required. Cloud
backends are one-line swaps via
`[embedding|index|bm25|rerank|llm] backend = …` in `cfg`.

The `CLI` constructs the pipeline and registers the thin `Tool`
adapter:

```python
# inside CLI.__init__ — see README §Final composition for the full wiring
embedder = self._build_embedder()                   # default LocalEmbedder (§1.5.5)
store    = self._build_store()                      # default NumpyCosineStore (§1.7)
bm25     = self._build_bm25().load()                # default FastembedBM25Index (§1.6, free)
sym_idx  = build_symbol_index(self._cfg.repo_root)  # §3.9
scip     = load_scip("index.scip") if Path("index.scip").exists() else None

pipeline = RagPipeline(
    embedder, store, bm25,                          # positional: index trio
    cfg          = self._cfg.rag,                   # RagConfig slice
    symbol_index = sym_idx,
    scip_graph   = scip,
    repo_path    = self._cfg.repo_root,
    llm          = llm,                              # §17 router (already built above)
)
tools.register(RagSearchTool(pipeline))             # thin Tool adapter
```

The `RagSearchTool` itself is a five-line `Tool` subclass — its only
job is to expose `pipeline.search()` to the LLM tool-calling loop:

```python
# tools/rag_search.py
class RagSearchTool(Tool):
    name   = "rag_search"
    schema = {"query": "str", "k": "int|null"}

    def __init__(self, pipeline: RagPipeline):
        self._pipeline = pipeline

    def run(self, query: str, k: int | None = None,
            history: list[dict] | None = None) -> dict:
        return self._pipeline.search(query, history=history)
```

### Class-responsibility cheatsheet

| Class                     | Owns                                | Swap when                            |
|---------------------------|-------------------------------------|--------------------------------------|
| `RagConfig`               | All retrieval tunables              | A/B test recall settings             |
| `QueryRewriter`           | History condense + HyDE             | Try query2doc / step-back            |
| `DenseRetriever`          | ANN over the §1 vectors (default = `NumpyCosineStore`, free) | Move to Chroma / FAISS / Qdrant / pgvector at scale |
| `BM25Retriever`           | Sparse keyword score (default = `FastembedBM25Index` via `fastembed` + `Qdrant/bm25`, free; alt = `RankBM25Index`) | Try SPLADE / BGE-M3 sparse |
| `SymbolRetriever`         | Exact-name → §3 symbols             | Promote to LSP `workspaceSymbol`     |
| `RipgrepRetriever`        | Literal-string fallback             | Replace with `git grep`              |
| `RrfFuser`                | Score-free rank merge               | Try learned fusion (linear combo)    |
| `CrossEncoderReranker`    | Pairwise relevance scoring (default = `bge-reranker-v2-m3`, free, local) | Swap to managed Cohere / Voyage rerank for SOTA on code |
| `MmrDiversifier`          | Kill near-duplicate chunks          | Try DPP / clustering                 |
| `GraphExpander`           | SCIP 1-hop neighbour pull           | Add LSP call hierarchy               |
| `RecencyBoost`            | git-mtime exponential decay bump    | Disable for golden-set evals         |
| `ContextPacker`           | Token-budgeted assembly             | Add per-chunk highlights             |
| `QueryCache`              | Flag-keyed result cache             | Move to Redis for shared sessions    |
| `QueryEmbedCache`         | sha1(query|model) → vector cache    | Move to Redis for shared sessions    |
| `CragGate`                | Low-confidence escalation trigger   | Hook into telemetry-driven thresholds|
| `IdentifierExtractor`     | Shared CamelCase / snake_case regex | Switch to a tree-sitter token query  |
| `RagPipeline`             | End-to-end composition + ordering   | Wrap behind tool / HTTP endpoint     |

Each class is unit-testable with a fixture index of ~200 records; the
pipeline test asserts "given query Q, the §4 patcher's permitted_paths
contains the file we expect to edit."

### Class diagram

Left-to-right is the runtime order of a single `RagPipeline.search(query)`
call. `◇──` = owns, `──▶` = produces, `═══` = optional / feature-flagged.

```text
                       ┌──────────────────┐
                       │    RagConfig     │  (frozen, injected)
                       └────────┬─────────┘
                                │
                                ▼
                       ┌──────────────────┐
                       │   RagPipeline    │  ── orchestrator / facade
                       └─┬──┬──┬──┬──┬──┬─┘
          ┌──────────────┘  │  │  │  │  └──────────────┐
          │  ┌──────────────┘  │  │  └──────────────┐  │
          ▼  ▼                 ▼  ▼                 ▼  ▼
   ┌──────────────┐    ┌────────────────┐    ┌──────────────┐
   │ QueryCache   │═══▶│ QueryRewriter  │    │   CragGate   │═══▶ escalate
   │ (flag-keyed) │    │ (history+HyDE) │    │  (low-conf)  │     to web/LLM
   └──────────────┘    └────────┬───────┘    └──────▲───────┘
                                │ rewritten query           │
                                ▼                           │
                  ┌────────────────────────────┐            │
                  │      Retrievers (parallel) │            │
                  ├────────────────────────────┤            │
                  │ DenseRetriever  (§1 vec)   │            │
                  │ BM25Retriever   (sparse)   │            │
                  │ SymbolRetriever (§3 AST)   │            │
                  │ RipgrepRetriever (literal) │            │
                  └──────────────┬─────────────┘            │
                                 │ 4 ranked lists           │
                                 ▼                          │
                       ┌──────────────────┐                 │
                       │     RrfFuser     │                 │
                       │ (rank-only merge)│                 │
                       └────────┬─────────┘                 │
                                │ unified hits              │
                                ▼                           │
                       ┌──────────────────┐                 │
                       │   RecencyBoost   │═══ git-mtime    │
                       │  (decay bump)    │    decay        │
                       └────────┬─────────┘                 │
                                ▼                           │
                       ┌──────────────────┐                 │
                       │ CrossEncoder-    │                 │
                       │   Reranker       │ ── confidence ──┘
                       └────────┬─────────┘
                                ▼
                       ┌──────────────────┐
                       │  MmrDiversifier  │  (kill near-dupes)
                       └────────┬─────────┘
                                ▼
                       ┌──────────────────┐
                       │  GraphExpander   │═══ §3 SCIP 1-hop
                       └────────┬─────────┘
                                ▼
                       ┌──────────────────┐
                       │  ContextPacker   │  (token budget §10)
                       └────────┬─────────┘
                                ▼
                     packed prompt → §9 / §4

  Legend:  ◇── owns / composes   ──▶ produces   ═══ optional / flagged
```

Only `RagPipeline` is exported. Every collaborator in the column above
can be swapped per the cheatsheet without touching the agent loop or §4
patcher's `permitted_paths`.




