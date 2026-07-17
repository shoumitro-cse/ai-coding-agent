# Cursor-like coding agent — plan

This repo is split into two top-level folders:

```text

├── plan/           ← you are here — design docs, one .md per component
│   ├── README.md           overview, build order, workflow diagram
│   └── 01..25-*.md         one file per component (the spec)
└── coding_agent/   ← source code that implements the plan
    ├── src/agent/          Python package (mirrors plan numbers 1-to-1)
    ├── tests/              unit + integration
    ├── evals/              [15] end-to-end task suite
    └── .agent/             runtime state (config, sessions, index, logs)
```

- **`plan/` is the contract.** Every numbered component (`[01]`–`[25]`)
  has a matching spec file here. Edit the plan first, then the code.
- **`coding_agent/` is the implementation.** Folder names under
  `src/agent/` map directly to the component numbers (see
  [folder structure](#world-class-folder-structure) below).
- **Cross-reference rule:** when a code module changes scope, update its
  plan file in the same commit.

## Component groups

- **1–8** — core edit loop
- **9–12** — production hardening (tool calling, budget, sandbox, redaction)
- **13–20** — ops & integration (UX, telemetry, evals, errors, routing, MCP, LSP, persistence)
- **21–25** — UX & polish (system prompt, planning, config, permissions, prompt caching)

## Components

|  # | File | Purpose |
|----|------|---------|
|  0 | [Full agent class diagram](00-full-class-diagram.md) | One picture of every class in 01–25, plus drill-downs (LLM stack, RAG, tools/sandbox) and the `CLI.__init__` build order |
|  1 | [Code indexing](01-code-indexing.md)            | Understand the full repo |
|  2 | [RAG search](02-rag-search.md)                  | Find related files |
|  3 | [AST parsing](03-ast-parsing.md)                | Understand functions / classes |
|  4 | [Patch editing](04-patch-editing.md)            | Safe file changes |
|  5 | [Terminal execution](05-terminal-execution.md)  | Run tests and commands |
|  6 | [Memory / context](06-memory-context.md)        | Remember previous steps |
|  7 | [Git diff review](07-git-diff-review.md)        | Show what changed |
|  8 | [Safety limits](08-safety-limits.md)            | Avoid deleting files accidentally |
|  9 | [Tool / function calling](09-tool-calling.md)   | Let the LLM actually drive 1–8 |
| 10 | [Context budgeting](10-context-budgeting.md)    | Fit prompt + chunks + memory in window |
| 11 | [Sandboxed execution](11-sandboxed-execution.md)| Contain the blast radius of section 5 |
| 12 | [Secret redaction](12-secret-redaction.md)      | Don't leak `.env`, keys, tokens |
| 13 | [Streaming output](13-streaming.md)             | Token-by-token UX |
| 14 | [Telemetry & cost](14-telemetry.md)             | Track tokens, latency, $ per call |
| 15 | [Eval harness](15-eval-harness.md)              | Regression tests for the agent itself |
| 16 | [API error handling](16-api-errors.md)          | Backoff on 429 / 5xx / context overflow |
| 17 | [Model routing](17-model-routing.md)            | Cheap model for summaries, strong for patches |
| 18 | [MCP integration](18-mcp.md)                    | Plug in external tool servers |
| 19 | [LSP integration](19-lsp.md)                    | Cross-language go-to-def / find-refs |
| 20 | [Persistence & concurrency](20-persistence.md)  | Resume across restart, repo locking |
| 21 | [System prompt design](21-system-prompt.md)     | Tool-use rules, diff format, refusal policy |
| 22 | [Planning & decomposition](22-planning.md)      | Break a task into sub-tasks, coord multi-file edits |
| 23 | [Configuration](23-config.md)                   | Single `.agent/config.toml` for scattered constants |
| 24 | [Permissions & .agentignore](24-permissions.md) | Per-tool approval, file visibility |
| 25 | [Prompt caching](25-prompt-caching.md)          | 90% discount on cached prefixes |

## Recommended stack

- **Backend:** Python or Node.js
- **LLM:** **default = `LocalLLMClient`** (free, runs Ollama / llama.cpp / vLLM with a small instruction-tuned model — e.g. `qwen2.5-coder:7b` or `llama3.1:8b-instruct`); falls back to `AnthropicClient` (Claude) when a key is configured, or `OpenAIClient` for GPT models. All three implement the same `LLMClient` ABC — swap with one config line.
- **Search:** ripgrep + embeddings (default = `LocalEmbedder` running `sentence-transformers/all-MiniLM-L6-v2` via the `fastembed` ONNX runtime — free / offline, no PyTorch dep, same runtime as `FastembedBM25Index`; swap to BGE / E5 for higher accuracy with one config line)
- **Vector DB:** **default = `NumpyCosineStore`** (custom cosine-similarity model, no external DB); opt-in: Chroma / FAISS / Qdrant
- **Sparse retriever:** **default = `fastembed` + `Qdrant/bm25`** (free, open-source IDF model loaded once via `fastembed.SparseTextEmbedding`); zero-extra-dep alternative: `rank_bm25` (pure-Python, in-process)
- **Editor:** CLI first, VS Code extension later
- **Code editing:** unified diff patches
- **Terminal:** subprocess (wrapped in a sandbox — see [11](11-sandboxed-execution.md))

## Build order

Each step lists the component file(s) it implements (in `[brackets]`).
Build top-down — every step assumes the previous ones work.

### Stage A — Core edit loop (walking skeleton)

1. Build CLI agent skeleton (arg parsing, REPL, log dir)
2. Add file search + read tool                              `[—]`
3. Add write / edit (patch) tool                            `[04]`
4. Add terminal command tool                                `[05]`
5. Wrap terminal in a sandbox                               `[11]`
6. Add safety gate around writes + commands                 `[08]`
7. Add tool-calling loop (LLM drives steps 2–6)             `[09]`
8. Add test-fix retry loop (orchestrator over 3 + 4 + 7)    `[04 + 05 + 09]`

### Stage B — Retrieval & context

 9. Add repo indexing + RAG search                          `[01 + 02]`
10. Add AST parsing                                         `[03]`
11. Add token-aware context packer                          `[10]`
12. Add conversation + long-term memory                     `[06]`

### Stage C — Review, safety, observability

13. Add diff review / approve / revert                      `[07]`
14. Add secret redaction at egress                          `[12]`
15. Add streaming output                                    `[13]`
16. Add telemetry & cost tracking                           `[14]`
17. Add eval harness                                        `[15]`

### Stage D — Resilience & integrations

18. Add API error handling + retries                        `[16]`
19. Add model routing (cheap vs strong)                     `[17]`
20. Add MCP integration                                     `[18]`
21. Add LSP integration                                     `[19]`
22. Add session persistence + repo locking                  `[20]`

### Stage E — UX & polish

23. Author the system prompt                                `[21]`
24. Add planning & decomposition loop                       `[22]`
25. Centralize config in `.agent/config.toml`               `[23]`
26. Add permissions + `.agentignore`                        `[24]`
27. Add prompt caching                                      `[25]`
28. Convert it into a VS Code extension

## Full agent workflow

How the components fit into one Cursor-like loop. Components 1–11
appear as boxes; **[12], [14], [15], [16], [18], [19] are cross-cutting** —
they wrap every edge and are listed under the diagram. The remaining
components (13, 17, 20–25) attach to specific boxes (mostly the LLM
call and SETUP).

### High-level flow

```text
  ╔══════════════════════ SETUP (once per session) ══════════════════════╗
  ║                                                                      ║
  ║   ┌───────────────────────┐      ┌────────────────────────────────┐  ║
  ║   │ Load config + secrets │ ───► │ [01] Index repo                │  ║
  ║   │   [23] [24]           │      │   - read files / chunk / embed │  ║
  ║   │ Acquire repo lock[20] │      │   - store in vector DB         │  ║
  ║   └───────────────────────┘      └────────────────────────────────┘  ║
  ║                                                                      ║
  ╚══════════════════════════════════╤═══════════════════════════════════╝
                                     ▼
  ╔════════════════════════ PER-TURN LOOP ═══════════════════════════════╗
  ║                                                                      ║
  ║   ┌─────────────────────────┐                                        ║
  ║   │   User prompt / task    │ ◄──── (resume from [20] persistence)   ║
  ║   └────────────┬────────────┘                                        ║
  ║                ▼                                                     ║
  ║   ┌─────────────────────────┐                                        ║
  ║   │ [22] Plan / decompose   │  (skip for trivial tasks)              ║
  ║   └────────────┬────────────┘                                        ║
  ║                ▼                                                     ║
  ║   ┌─────────────────────────┐    ┌─────────────────────────┐         ║
  ║   │ [02] RAG search top-k   │ ─► │ [03] AST parse symbols  │         ║
  ║   └─────────────────────────┘    └────────────┬────────────┘         ║
  ║                                               ▼                      ║
  ║   ┌──────────────────────────────────────────────────────────┐       ║
  ║   │ [10] Pack context under token budget                     │       ║
  ║   │ [06] Inject conversation + long-term memory              │       ║
  ║   └────────────────────────┬─────────────────────────────────┘       ║
  ║                            ▼                                         ║
  ║   ┌──────────────────────────────────────────────────────────┐       ║
  ║   │ [09] LLM tool-call loop  (bounded by max_steps)          │       ║
  ║   │   [21] system prompt   [17] model routing                │       ║
  ║   │   [13] streaming reply [25] prompt cache                 │       ║
  ║   └────────────────────────┬─────────────────────────────────┘       ║
  ║                            ▼                                         ║
  ║                ┌───────────────────────┐                             ║
  ║                │ Tool call requested?  │                             ║
  ║                └───┬───────────────┬───┘                             ║
  ║                yes │               │ no  (final answer)              ║
  ║                    ▼               └────────────┐                    ║
  ║   ┌──────────────────────────────────┐          │                    ║
  ║   │ [08] Safety gate + [24] perms    │          │                    ║
  ║   │   path inside repo? cmd allowed? │          │                    ║
  ║   │   confirm if risky               │          │                    ║
  ║   └──────────┬───────────────────────┘          │                    ║
  ║              ▼                                  │                    ║
  ║   ┌─────────────────────┐  ┌─────────────────┐  │                    ║
  ║   │ [04] Patch editing  │  │ [11] Sandbox +  │  │                    ║
  ║   │   generate diff     │  │ [05] terminal   │  │                    ║
  ║   │   git apply         │  │   tests / lint  │  │                    ║
  ║   └──────────┬──────────┘  └────────┬────────┘  │                    ║
  ║              └────────┬─────────────┘           │                    ║
  ║                       ▼                         │                    ║
  ║         ┌───────────────────────────┐           │                    ║
  ║         │ Feed tool result back ────┼──────────►│ (back into [09])   ║
  ║         │ [01] reindex changed files│                                ║
  ║         └───────────────────────────┘                                ║
  ║                                                                      ║
  ║                            ▼ (LLM finished)                          ║
  ║                ┌───────────────────────┐                             ║
  ║                │ Tests pass?  [05][11] │                             ║
  ║                └───┬───────────────┬───┘                             ║
  ║                 no │               │ yes                             ║
  ║                    ▼               ▼                                 ║
  ║   ┌──────────────────────┐  ┌────────────────────────┐               ║
  ║   │ Feed stderr to LLM   │  │ [07] Git diff review   │               ║
  ║   │ revert via git stash │  │   show / approve /     │               ║
  ║   │ [06] log failure     │  │   reject               │               ║
  ║   └──────────┬───────────┘  └─────┬────────────┬─────┘               ║
  ║              │                    │ approve    │ reject              ║
  ║              │                    ▼            ▼                     ║
  ║              │         ┌──────────────────┐  ┌──────────────────┐    ║
  ║              │         │ git commit       │  │ git stash / drop │    ║
  ║              │         │ [06] save memory │  │ [06] log reject  │    ║
  ║              │         │ [20] persist     │  │                  │    ║
  ║              │         └────────┬─────────┘  └────────┬─────────┘    ║
  ║              │                  ▼                     │              ║
  ║              │            (task done)                 │              ║
  ║              ▼                                        ▼              ║
  ║   ┌────────────────────────────────────────────────────────┐         ║
  ║   │ retries < N ?  ── yes ──► back to "Plan / decompose"   │         ║
  ║   │                ── no  ──► give up, report failure      │         ║
  ║   └────────────────────────────────────────────────────────┘         ║
  ║                                                                      ║
  ╚══════════════════════════════════════════════════════════════════════╝

  Cross-cutting (wraps every arrow leaving the process):
    [12] redact secrets from every outbound payload + log line
    [14] telemetry: tokens, latency, cost per call
    [15] eval harness runs the whole loop in CI
    [16] every LLM call goes through retry / backoff
    [18] MCP tool servers register into [09]'s tool registry
    [19] LSP results enrich [03] AST context
```

### Step-by-step

```text
SETUP (once)
  S1.  Load config + secrets               [23] [24]
  S2.  Acquire repo lock                   [20]
  S3.  Build / load index                  [01]

PER TURN
   1.  Receive user task (or resume)       [20]
   2.  Plan / decompose (optional)         [22]
   3.  RAG search top-k chunks             [02]
   4.  AST parse candidates                [03]
   5.  Pack context under token budget     [10] + [06]
   6.  LLM tool-call loop (max_steps)      [09] [21] [17] [13] [25]
         ├─ outbound payload redacted      [12]
         ├─ call resilient + retried       [16]
         └─ telemetry recorded             [14]
   7.  For each tool call:
         a. Safety gate + permissions      [08] [24]
         b. Apply patch  OR  run command   [04]  /  [11] + [05]
         c. Reindex changed files          [01]
         d. Feed result back into step 6
   8.  When LLM finishes: run tests        [11] + [05]
         PASS → step 9
         FAIL → feed stderr back, revert,
                if retries < N → step 2
   9.  Diff review                         [07]
         approve → git commit + save       [06] [20]
         reject  → git stash + log
  10.  Update memory                       [06]

CROSS-CUTTING (always on)
  [12] redact   [14] telemetry   [15] evals (CI)
  [16] retries  [18] MCP tools   [19] LSP enrichment
```

### Decision rules I follow

- **Add a new tool only when the LLM keeps failing without it.**
  (Not when *you* think it'd be cool.)
- **Add a new component only when removing it would break the agent.**
  Defer everything else.
- **If a feature can be a 5-line shell-out to `git` / `rg` / `tree-sitter`,
  do that.** Don't write a Python wrapper around it.
- **Every external call goes through one chokepoint** (`llm_call`,
  `run_tool`, `read_file`). That's where redaction, retry, telemetry,
  and permissions hook in. *One* place each.
- **Test the agent like a function**: input = task + repo state,
  output = diff + exit code. That's all the eval harness needs.

### World-class folder structure

Optimised for: clear ownership, easy testing, painless refactor,
plugin-friendly. Mirrors the 25 components 1-to-1 so a new contributor
can find code from a plan file in under 10 seconds.

Repo root has two siblings:

```text

├── plan/          ← design docs (this folder)
└── coding_agent/  ← implementation, expanded below
```

Inside `coding_agent/`:

```text
coding_agent/
├── pyproject.toml              # uv / poetry / hatch — one source of truth
├── README.md
├── .agent/                     # runtime state (gitignored except samples)
│   ├── config.toml             # [23]
│   ├── config.sample.toml
│   ├── .agentignore            # [24]
│   ├── sessions/               # [20] persisted conversations
│   │   └── <session-id>.json
│   ├── memory/                 # [06] long-term notes
│   │   └── notes.jsonl
│   ├── index/                  # [01] vector store + manifest
│   │   ├── vectors.npz         # default NumpyCosineStore: L2-normalised matrix
│   │   ├── meta.jsonl          # default NumpyCosineStore: per-row metadata
│   │   └── manifest.json       # embed_model + dim + index_version (parity check)
│   │   # opt-in backends write here too: chroma/, faiss.idx, qdrant/…
│   ├── cache/                  # [25] prompt-cache breakpoints
│   └── logs/                   # [14] telemetry JSONL, rotated daily
│
├── prompts/                    # [21] all system / planner prompts live here, NEVER in .py
│   ├── system.md               # loaded by SystemPrompt
│   ├── planner.md              # loaded by Planner
│   └── tools.md                # tool-use rules appended to system prompt
│
├── src/
│   └── agent/
│       ├── __init__.py         # re-exports CLI; no logic
│       ├── __main__.py         # `python -m agent` → sys.exit(CLI(sys.argv[1:]).run())
│       ├── cli.py              # class CLI — composition root: argparse/typer, REPL, --resume
│       │
│       ├── core/               # orchestration only — the only place wiring lives
│       │   ├── __init__.py
│       │   ├── loop.py         # class AgentLoop      — the ~30-line heart
│       │   ├── test_fix.py     # class TestFixOrchestrator   [step 8] test → fix → revert
│       │   ├── planner.py      # class Planner        [22] plan / decompose
│       │   ├── prompt.py       # class SystemPrompt   [21] template + versioning
│       │   ├── budget.py       # class ContextBudget  [10] token-aware packer
│       │   └── rag_pipeline.py # class RagPipeline + RagConfig  [02] orchestrator (rewriter→retrievers→fuser→reranker→mmr→graph→packer)
│       │
│       ├── llm/                # every wrapper around the model call — all implement LLMClient
│       │   ├── __init__.py
│       │   ├── base.py         # class LLMClient (ABC)               — .chat(messages, tools)
│       │   ├── local_client.py  # class LocalLLMClient(LLMClient)  — DEFAULT, free (Ollama / llama.cpp / vLLM)
│       │   ├── anthropic_client.py # class AnthropicClient(LLMClient)  — paid fallback when key configured
│       │   ├── openai_client.py    # class OpenAIClient(LLMClient)     — opt-in via [llm] backend = "openai"
│       │   ├── resilient.py    # class ResilientLLM(LLMClient)   [16] retry / backoff / overflow
│       │   ├── routing.py      # class ModelRouter(LLMClient)    [17] cheap vs strong
│       │   ├── streaming.py    # class StreamingLLM(LLMClient)   [13] token iterator
│       │   ├── cache.py        # class PromptCache(LLMClient)    [25] cache breakpoints
│       │   ├── redact.py       # class Redactor                  [12] regex scrubber (helper)
│       │   └── redacting_llm.py    # class RedactingLLM(LLMClient)   [12] decorator using Redactor
│       │
│       ├── tools/              # one file per tool, one class per file
│       │   ├── __init__.py     # re-exports only — no logic
│       │   ├── base.py         # class Tool (ABC / Protocol) — name, schema, run()
│       │   ├── registry.py     # class ToolRegistry — dict[str, Tool], .dispatch()
│       │   ├── read_file.py    # class ReadFileTool(Tool)
│       │   ├── write_file.py   # class WriteFileTool(Tool)       [04] uses patch/
│       │   ├── run_shell.py    # class RunShellTool(Tool)        [05] uses sandbox/
│       │   ├── search.py       # class SearchTool(Tool)          ripgrep wrapper
│       │   ├── rag_search.py   # class RagSearchTool(Tool)       [02]
│       │   ├── ast_query.py    # class AstQueryTool(Tool)        [03]
│       │   └── git_ops.py      # class GitOpsTool(Tool)          diff / stash / commit (used by review/)
│       │
│       ├── patch/              # [04]
│       │   ├── __init__.py
│       │   ├── unified_diff.py # class UnifiedDiff   — parse + validate
│       │   ├── apply.py        # class PatchApplier  — `git apply` wrapper
│       │   └── revert.py       # class StashRevert   — stash-based undo
│       │
│       ├── sandbox/            # [11]
│       │   ├── __init__.py     # re-exports Sandbox ABC + DockerSandbox / LocalSandbox
│       │   ├── policy.py       # class SandboxPolicy — cpu/mem/time/network limits dataclass
│       │   ├── base.py         # class Sandbox (ABC) — .exec(cmd, cwd) -> ExecResult
│       │   ├── docker.py       # class DockerSandbox(Sandbox) — default backend
│       │   └── local.py        # class LocalSandbox(Sandbox)  — trusted-use fallback
│       │
│       ├── safety/             # [08] + [24]
│       │   ├── __init__.py
│       │   ├── gate.py         # class SafetyGate         — path/command policy
│       │   ├── permissions.py  # class PermissionPolicy   — per-tool allow/ask/deny
│       │   └── ignore.py       # class IgnoreMatcher      — .agentignore matcher
│       │
│       ├── index/              # [01]
│       │   ├── __init__.py     # re-exports Embedder + VectorStore + BM25Index ABCs and backends
│       │   ├── chunker.py      # class AstChunker         — ast-aware splitter
│       │   ├── embedder.py         # class Embedder (ABC) — .embed(texts) -> list[list[float]]
│       │   ├── embedder_local.py   # class LocalEmbedder(Embedder)  — DEFAULT, free, no key
│       │   ├── embedder_openai.py  # class OpenAIEmbedder(Embedder) — opt-in via config
│       │   ├── embedder_cohere.py  # class CohereEmbedder(Embedder) — opt-in via config
│       │   ├── bm25.py             # class BM25Index (ABC) — .index(docs), .search(query, k)
│       │   ├── bm25_fastembed.py   # class FastembedBM25Index(BM25Index) — DEFAULT, fastembed + Qdrant/bm25, free
│       │   ├── bm25_rank.py        # class RankBM25Index(BM25Index)     — zero-extra-dep fallback (rank_bm25)
│       │   ├── store.py            # class VectorStore (ABC)
│       │   ├── store_numpy.py     # class NumpyCosineStore(VectorStore) — DEFAULT, custom cosine similarity, no external DB
│       │   ├── store_chroma.py    # class ChromaStore(VectorStore)     — opt-in
│       │   ├── store_faiss.py     # class FaissStore(VectorStore)      — opt-in
│       │   ├── store_qdrant.py    # class QdrantStore(VectorStore)     — opt-in
│       │   └── reindex.py      # class Indexer            — incremental on changed files
│       │
│       ├── memory/             # [06] + [20]
│       │   ├── __init__.py
│       │   ├── conversation.py # class ConversationMemory — short-term ring buffer
│       │   ├── notes.py        # class NotesStore         — long-term JSONL
│       │   ├── session.py      # class SessionStore       [20] save/load/resume
│       │   └── lock.py         # class RepoLock           [20] flock context manager
│       │
│       ├── review/             # [07]
│       │   ├── __init__.py
│       │   ├── diff_view.py    # class DiffViewer         — render via `delta`/`bat`
│       │   ├── approval.py     # class Approver (ABC)     — .approve(diff) -> Decision
│       │   ├── approver_cli.py     # class CliApprover(Approver)     — default
│       │   └── approver_vscode.py  # class VscodeApprover(Approver)  — used by extensions/vscode
│       │
│       ├── telemetry/          # [14]
│       │   ├── __init__.py
│       │   ├── logger.py       # class TelemetryLogger    — structured JSONL writer
│       │   ├── cost.py         # class CostCalculator     — tokens × price table
│       │   └── tracer.py       # class TracingLLM(LLMClient) — decorator over LLMClient
│       │
│       ├── integrations/
│       │   ├── __init__.py
│       │   ├── mcp/            # [18]
│       │   │   ├── __init__.py
│       │   │   ├── client.py   # class McpClient — speaks MCP protocol to one server
│       │   │   ├── adapter.py  # class McpToolAdapter(Tool) — wraps remote MCP tool as local Tool
│       │   │   └── registry.py # class McpRegistry — discovers servers, registers adapters into ToolRegistry
│       │   └── lsp/            # [19]
│       │       ├── __init__.py
│       │       ├── client.py   # class LspClient — pyright/tsserver wrapper
│       │       └── enrich.py   # class LspEnricher — feeds go-to-def/find-refs into AstQueryTool
│       │
│       └── config/             # [23]
│           ├── __init__.py
│           ├── schema.py       # class AgentConfig (pydantic BaseModel)
│           ├── load.py         # class ConfigLoader — toml + env merge; .load() -> AgentConfig
│           └── defaults.toml   # ships in package; [embedding] backend = "local" is default
│
├── tests/                      # mirrors coding_agent/src/agent/ layout 1-to-1
│   ├── unit/
│   │   ├── core/               # test_loop.py, test_budget.py, test_planner.py, ...
│   │   ├── llm/                # test_resilient.py, test_routing.py, test_redacting_llm.py, ...
│   │   ├── tools/              # one test_xxx.py per tool
│   │   ├── patch/              # test_unified_diff.py, test_apply.py, test_revert.py
│   │   ├── sandbox/            # test_docker.py, test_local.py, test_policy.py
│   │   ├── safety/             # test_gate.py, test_permissions.py, test_ignore.py
│   │   ├── index/              # test_chunker.py, test_local_embedder.py, test_numpy_store.py, test_chroma_store.py, …
│   │   ├── memory/             # test_conversation.py, test_session.py, test_lock.py, ...
│   │   ├── review/             # test_diff_view.py, test_approver_cli.py
│   │   ├── telemetry/          # test_logger.py, test_cost.py, test_tracer.py
│   │   ├── integrations/       # test_mcp_client.py, test_lsp_client.py, ...
│   │   └── config/             # test_loader.py, test_schema.py
│   ├── integration/
│   │   ├── test_tool_loop.py   # mocked LLM, real tools
│   │   ├── test_sandbox.py     # real docker
│   │   └── test_indexing.py    # real LocalEmbedder + NumpyCosineStore on fixture repo (free defaults)
│   └── fixtures/
│       └── sample_repo/        # mini git repo used by tests
│
├── evals/                      # [15] — separate from tests/
│   ├── __init__.py
│   ├── task.py                 # class EvalTask  — yaml-loaded spec (repo, prompt, success check)
│   ├── runner.py               # class EvalRunner — __init__(agent_factory), .run_all() -> Report
│   ├── report.py               # class Report     — pass-rate, per-task results, JSON serializer
│   ├── tasks/                  # one yaml per task
│   │   ├── 001-rename-fn.yaml
│   │   ├── 002-fix-failing-test.yaml
│   │   └── ...
│   ├── fixtures/               # frozen target repos
│   └── reports/                # nightly pass-rate JSON, gitignored
│
├── scripts/                    # one-shot dev tools, not shipped
│   ├── reindex.py              # invokes Indexer directly
│   ├── replay_session.py       # debug a saved SessionStore entry
│   └── bench_tokens.py
│
├── extensions/
│   └── vscode/                 # last — wraps coding_agent/src/agent/ unchanged
│       ├── package.json
│       └── src/extension.ts    # class AgentExtension — spawns CLI subprocess, bridges VscodeApprover
```

### Why this layout

- **`core/` is tiny on purpose.** If `loop.py` grows past 200 lines you're
  doing something wrong — push logic into `tools/`, `llm/`, or `safety/`.
- **`tools/` is a flat folder of single-file tools.** New tool = new file
  + one line in `__init__.py`. No god-class.
- **`llm/` owns every wrapper around the model call.** Redaction,
  retry, routing, cache, streaming all live next to each other so you
  can read the chokepoint in one sitting.
- **`.agent/` is runtime state, never imported.** Lets you `rm -rf .agent`
  and start fresh without touching code.
- **`evals/` is separate from `tests/`** because evals are slow, flaky,
  cost money, and run nightly — not on every commit.
- **`integrations/{mcp,lsp}` are sub-packages** so they can be optional
  extras (`pip install coding-agent[mcp]`).
- **`extensions/vscode/` is at the repo root**, not inside `src/`, so
  the Python package stays publishable to PyPI without dragging
  TypeScript along.
- **`tests/` mirrors `src/` exactly** — no thinking required to find the
  test for any module.

### Anti-patterns to avoid

- ❌ A `utils/` folder. (It always becomes a junk drawer. Put helpers
  as private methods on the class that needs them.)
- ❌ A `BaseAgent` class with subclasses *for variant agents*. There is
  only **one** `AgentLoop`. Vary behaviour through the classes you
  inject (`LLMClient`, `Tool`, `Sandbox`, `Approver`), **not** by
  subclassing `AgentLoop`. (Inheritance is reserved for ABC → backend
  pairs like `Sandbox → DockerSandbox` and for `LLMClient` decorators.)
- ❌ Free functions in module public APIs. Per the
  [OOP requirements](#oop-requirements), every component is a class;
  module-level helpers must be `_private` and used only inside the same
  file.
- ❌ Module-level singletons or globals (`TOOLS = [...]`, `_client = ...`).
  Construct everything in `CLI.__init__` and pass it down.
- ❌ Putting prompts in `.py` files as triple-quoted strings.
  Put them in `prompts/*.md` and load at runtime via `SystemPrompt` —
  easier to diff, easier to A/B.
- ❌ Async everywhere. Use sync until streaming forces async, then
  isolate it in `StreamingLLM` (`llm/streaming.py`) only.
- ❌ A plugin system before you have 2 plugins. YAGNI.

### OOP requirements

All implementation code under `coding_agent/src/agent/` **must** be
written using classes. This is a hard project rule — not a style
preference — so that every component has a clear owner, a clear
lifecycle, and a clear seam for testing and dependency injection.

**Rules**

1. **One primary class per module.** The filename and the class name
   match (`read_file.py` → `class ReadFileTool`, `loop.py` → `class
   AgentLoop`, `redact.py` → `class Redactor`, etc.).
2. **Every component (1–25) is a class.** The folder map in
   [World-class folder structure](#world-class-folder-structure)
   doubles as the class list. Examples:
   - `core/loop.py` → `AgentLoop`
   - `core/planner.py` → `Planner`            *(component [22])*
   - `core/budget.py` → `ContextBudget`        *(component [10])*
   - `core/rag_pipeline.py` → `RagPipeline` + `RagConfig` *(component [02], orchestrator wrapped by `RagSearchTool`)*
   - `core/prompt.py` → `SystemPrompt`         *(component [21])*
   - `llm/base.py` → `LLMClient` *(ABC)*
   - `llm/local_client.py` → `LocalLLMClient(LLMClient)` *(default — free; Ollama / llama.cpp / vLLM)*
   - `llm/anthropic_client.py` → `AnthropicClient(LLMClient)` *(paid fallback when ANTHROPIC_API_KEY set)*
   - `llm/openai_client.py` → `OpenAIClient(LLMClient)` *(opt-in)*
   - `llm/resilient.py` → `ResilientLLM`       *(component [16])*
   - `llm/routing.py` → `ModelRouter`          *(component [17])*
   - `llm/streaming.py` → `StreamingLLM`       *(component [13])*
   - `llm/cache.py` → `PromptCache`            *(component [25])*
   - `llm/redact.py` → `Redactor`              *(component [12], helper)*
   - `llm/redacting_llm.py` → `RedactingLLM`   *(component [12], decorator)*
   - `tools/base.py` → `Tool` *(abstract base / Protocol)*
   - `tools/registry.py` → `ToolRegistry`
   - `tools/*.py` → one `XxxTool(Tool)` subclass each
   - `patch/apply.py` → `PatchApplier`         *(component [04])*
   - `sandbox/base.py` → `Sandbox` *(ABC)*
   - `sandbox/docker.py` → `DockerSandbox(Sandbox)` *(component [11], default)*
   - `sandbox/local.py` → `LocalSandbox(Sandbox)`
   - `safety/gate.py` → `SafetyGate`           *(component [08])*
   - `safety/permissions.py` → `PermissionPolicy` *(component [24])*
   - `index/store.py` → `VectorStore` *(ABC)*  *(component [01])*
   - `index/store_numpy.py` → `NumpyCosineStore(VectorStore)` *(default — custom cosine similarity, no external DB)*
   - `index/store_chroma.py` → `ChromaStore(VectorStore)` *(opt-in)*
   - `index/bm25.py` → `BM25Index` *(ABC)*  *(component [01], sparse companion)*
   - `index/bm25_fastembed.py` → `FastembedBM25Index(BM25Index)` *(default — fastembed + `Qdrant/bm25`, free)*
   - `index/bm25_rank.py` → `RankBM25Index(BM25Index)` *(zero-extra-dep fallback via `rank_bm25`)*
   - `index/embedder.py` → `Embedder` *(ABC)*
   - `index/embedder_local.py` → `LocalEmbedder` *(default, free)*
   - `index/chunker.py` → `AstChunker`         *(component [03] feeds [01])*
   - `memory/conversation.py` → `ConversationMemory` *(component [06])*
   - `memory/session.py` → `SessionStore`      *(component [20])*
   - `memory/lock.py` → `RepoLock`             *(component [20])*
   - `review/diff_view.py` → `DiffViewer`      *(component [07])*
   - `telemetry/logger.py` → `TelemetryLogger` *(component [14])*
   - `integrations/mcp/client.py` → `McpClient` *(component [18])*
   - `integrations/mcp/adapter.py` → `McpToolAdapter(Tool)` *(component [18])*
   - `integrations/lsp/client.py` → `LspClient` *(component [19])*
   - `config/load.py` → `ConfigLoader`         *(component [23])*
3. **Use abstract base classes (ABCs) or `typing.Protocol` for any
   component with multiple backends.** Required for: `Tool`,
   `Sandbox` (docker / local), `VectorStore` (numpy / chroma / faiss /
   qdrant), `BM25Index` (fastembed / rank_bm25), `Embedder`
   (local / openai / cohere), `LLMClient` (local / anthropic / openai),
   `Approver` (cli / vscode).
4. **Constructor injection only.** Classes receive their dependencies
   through `__init__` — no module-level singletons, no global config
   reads inside methods. `AgentLoop` takes an `LLMClient`, a
   `ToolRegistry`, a `SafetyGate`, a `ConversationMemory`, a
   `ContextBudget`, etc.
5. **One responsibility per class.** If a class needs the words "and"
   or "also" to describe it, split it. Cross-cutting concerns
   (`Redactor`, `ResilientLLM`, `TelemetryLogger`, `PromptCache`)
   wrap `LLMClient` via composition (decorator pattern), not
   inheritance.
6. **No free functions in the public API of a module.** Module-level
   helpers are allowed *only* as private `_helpers` used by the class
   in the same file. The CLI entry (`__main__.py`, `cli.py`) may use
   a thin `main()` function whose only job is to construct and run
   the top-level classes.
7. **Tests instantiate classes directly.** `tests/` mirrors `src/`
   1-to-1 (see folder structure); each `test_xxx.py` exercises the
   matching class with fakes/mocks injected through the constructor.

**Example skeleton** (`core/loop.py`):

```python
class AgentLoop:
    def __init__(
        self,
        llm: LLMClient,
        tools: ToolRegistry,
        gate: SafetyGate,
        memory: ConversationMemory,
        budget: ContextBudget,
        max_steps: int = 10,
    ) -> None:
        self._llm = llm
        self._tools = tools
        self._gate = gate
        self._memory = memory
        self._budget = budget
        self._max_steps = max_steps

    def run(self, task: str) -> RunResult:
        ...
```

If a proposed change cannot be expressed as a class with constructor
injection, treat that as a design smell and revise the component
boundary before writing code.



## Coding class based steps for full architecture

A concrete, class-by-class build order. Every step here produces **one
or more classes** that conform to the [OOP requirements](#oop-requirements).
Each step lists: the file(s) to create, the class(es) inside them, the
dependencies injected through `__init__`, and the exit test that proves
the step works.

The order is the same as the [Build order](#build-order) stages
(A → E), but expressed as classes instead of features. Build top-down:
later steps wire earlier classes together via constructor injection.

### Stage A — Core edit loop (walking skeleton)

**Step 1 — Bootstrap package & CLI entry**

- Files: `coding_agent/src/agent/__init__.py`, `coding_agent/src/agent/__main__.py`,
  `coding_agent/src/agent/cli.py`
- Classes:
  - `class CLI` in `cli.py` — owns argparse/typer, REPL, `--resume`
    flag. Constructs the top-level `AgentLoop` and calls `.run()`.
- **Entry point:** `python -m agent` runs `agent/__main__.py`, whose
  only job is `sys.exit(CLI(sys.argv[1:]).run())`. A console-script
  alias `agent = agent.__main__:main` is declared in
  `pyproject.toml` so users can run `agent <task>` directly after
  `pip install`.
- DI: none yet (CLI is the composition root).
- Exit test: `python -m agent --help` prints usage.

**Step 2 — Tool base + read-only tools**

- Files: `coding_agent/src/agent/tools/base.py`, `tools/read_file.py`,
  `tools/search.py`, `tools/registry.py`
- Classes:
  - `class Tool` (ABC / `Protocol`) — `name`, `schema`, `run(**kwargs)`.
  - `class ReadFileTool(Tool)`
  - `class SearchTool(Tool)` — ripgrep wrapper
  - `class ToolRegistry` in `tools/registry.py` — holds `dict[str, Tool]`,
    method `dispatch(name, args) -> ToolResult`.
- DI: `ToolRegistry(tools: list[Tool])`.
- Exit test: unit test calls `ToolRegistry.dispatch("read_file", ...)`.

**Step 3 — Patch editing tool** *(component [04])*

- Files: `patch/unified_diff.py`, `patch/apply.py`, `patch/revert.py`,
  `tools/write_file.py`
- Classes:
  - `class UnifiedDiff` — parse + validate.
  - `class PatchApplier` — wraps `git apply`. `__init__(repo_root: Path)`.
  - `class StashRevert` — `__init__(repo_root)`, `.revert()`.
  - `class WriteFileTool(Tool)` — `__init__(applier: PatchApplier)`.
- Exit test: apply a known-good diff, then revert it; tree matches HEAD.

**Step 4 — Terminal tool** *(component [05])*

- Files: `tools/run_shell.py`
- Classes:
  - `class RunShellTool(Tool)` — for now wraps `subprocess.run`.
- Exit test: `RunShellTool().run(cmd="echo hi")` returns stdout.

**Step 5 — Sandbox** *(component [11])*

- Files: `sandbox/policy.py`, `sandbox/base.py`, `sandbox/local.py`, `sandbox/docker.py`
- Classes:
  - `class SandboxPolicy` in `policy.py` — cpu/mem/time/network limits dataclass.
  - `class Sandbox` (ABC) in `base.py` — `.exec(cmd, cwd) -> ExecResult`.
  - `class LocalSandbox(Sandbox)` — opt-in, trusted use only.
  - `class DockerSandbox(Sandbox)` — default. `__init__(image, policy)`.
- Rewire: `RunShellTool.__init__(sandbox: Sandbox)`.
- Exit test: `DockerSandbox` blocks `rm -rf /` and enforces wall-clock.

**Step 6 — Safety gate** *(component [08])*

- Files: `safety/gate.py`
- Classes:
  - `class SafetyGate` — `.check_path(p) / .check_command(c) -> Decision`.
- Rewire: `WriteFileTool` and `RunShellTool` call the gate before acting.
- Exit test: writes outside repo root are refused.

**Step 7 — LLM client + tool-calling loop** *(component [09])*

- Files: `llm/base.py`, `llm/local_client.py`, `llm/anthropic_client.py`, `llm/openai_client.py`, `core/loop.py`
- Classes:
  - `class LLMClient` (ABC) in `llm/base.py` — `.chat(messages, tools) -> Response`.
  - `class LocalLLMClient(LLMClient)` in `llm/local_client.py` — **default**.
    Talks to a locally-hosted model server (Ollama by default at
    `http://127.0.0.1:11434`; also supports llama.cpp's `llama-server`
    and vLLM via the OpenAI-compatible REST endpoint). Ships with a
    small instruction-tuned default (e.g. `qwen2.5-coder:7b`,
    `llama3.1:8b-instruct`, or `mistral:7b-instruct`). No API key, no
    egress; tool-calling emulated via JSON-in-prompt when the model
    doesn't natively support function-calling.
  - `class AnthropicClient(LLMClient)` in `llm/anthropic_client.py` —
    paid fallback. Auto-selected by `_build_llm()` when
    `ANTHROPIC_API_KEY` is present and `[llm] backend` is unset, or
    explicitly via `[llm] backend = "anthropic"`.
  - `class OpenAIClient(LLMClient)` in `llm/openai_client.py` —
    opt-in via `[llm] backend = "openai"`.
  - `class AgentLoop` — the heart, see skeleton in
    [OOP requirements](#oop-requirements).
- DI into `AgentLoop`: `LLMClient`, `ToolRegistry`, `SafetyGate`,
  `max_steps`. The concrete `LLMClient` is selected by
  `CLI._build_llm()` (see Final composition).
- Exit test: with **no** API keys set and Ollama running locally,
  `python -m agent` answers "rename a function in a fixture repo"
  end-to-end — zero network egress.

**Step 8 — Test-fix retry orchestrator**

- Files: `core/test_fix.py` *(new, optional)* or extend `AgentLoop`.
- Classes:
  - `class TestFixOrchestrator` — `__init__(loop: AgentLoop, runner:
    RunShellTool, max_retries=3)`. Runs tests, feeds stderr back, reverts
    via `StashRevert` on failure.
- Exit test: break a fixture test, agent fixes it within N retries.

### Stage B — Retrieval & context

**Step 9 — Indexing + RAG search** *(components [01] + [02])*

- Files: `index/chunker.py`, `index/embedder.py`,
  `index/embedder_local.py`, `index/embedder_openai.py`,
  `index/embedder_cohere.py`, `index/store.py`,
  `index/store_numpy.py`, `index/store_chroma.py`,
  `index/store_faiss.py`, `index/store_qdrant.py`,
  `index/bm25.py`, `index/bm25_fastembed.py`, `index/bm25_rank.py`,
  `index/reindex.py`, `core/rag_pipeline.py`, `tools/rag_search.py`
- Classes:
  - `class AstChunker` — splits files using tree-sitter.
  - `class Embedder` (ABC) in `embedder.py` — `.embed(texts: list[str]) ->
    list[list[float]]`. Concrete backends, one per file:
    - `class LocalEmbedder(Embedder)` in `embedder_local.py` — **default**.
      Runs a free local model via the `fastembed` ONNX runtime — the
      same dep already used by `FastembedBM25Index`, so dense + sparse
      share one model loader. Default model `sentence-transformers/all-MiniLM-L6-v2`
      (384 dim, ~80 MB, CPU-fast). Stronger free alternatives —
      `BAAI/bge-small-en-v1.5` (same speed), `BAAI/bge-base-en-v1.5`
      (768 dim), `intfloat/e5-base-v2` — are one-line model swaps.
      `sentence-transformers` is an opt-in fallback for models
      `fastembed` doesn't ship. No API key, no network.
    - `class OpenAIEmbedder(Embedder)` in `embedder_openai.py` — opt-in via
      config (`embedding.backend = "openai"`).
    - `class CohereEmbedder(Embedder)` in `embedder_cohere.py` — opt-in.
  - `class VectorStore` (ABC) in `store.py` — `.add(ids, vectors, metadata)`,
    `.search(vector, k) -> list[Hit]`. Concrete backends, one per file:
    - `class NumpyCosineStore(VectorStore)` in `store_numpy.py` — **default**.
      Custom similarity model: stores vectors in a single L2-normalised
      `numpy.ndarray`, scores via cosine similarity (one matmul), persists
      to `.agent/index/vectors.npz` + `meta.jsonl`. Zero external DB,
      zero network, fine up to ~10⁶ chunks on a laptop.
    - `class ChromaStore(VectorStore)` in `store_chroma.py` — opt-in via
      `[index] backend = "chroma"`.
    - `class FaissStore(VectorStore)` in `store_faiss.py` — opt-in.
    - `class QdrantStore(VectorStore)` in `store_qdrant.py` — opt-in.
  - `class BM25Index` (ABC) in `bm25.py` — sparse companion. Methods
    `.index(docs)`, `.search(query, k) -> list[(doc_idx, score)]`,
    `.save()` / `.load()`. Concrete backends, one per file:
    - `class FastembedBM25Index(BM25Index)` in `bm25_fastembed.py` —
      **default**, free. Uses `fastembed.SparseTextEmbedding("Qdrant/bm25")`;
      doc → `(int32 token-hash indices, float32 IDF values)`; sparse
      dot-product scoring. Persists to `.agent/bm25_fastembed.npz`.
    - `class RankBM25Index(BM25Index)` in `bm25_rank.py` —
      zero-extra-dep fallback via `rank_bm25.BM25Okapi`. Selected via
      `[bm25] backend = "rank_bm25"`.
  - `class Indexer` in `reindex.py` — `__init__(chunker, embedder,
    store, bm25)`, `.reindex()`, `.update(changed_paths)`. Wraps both the
    dense store and the BM25 companion so a single `.update()` keeps
    them in sync.
  - `class RagPipeline` in `core/rag_pipeline.py` — orchestrator (see
    [02-rag-search.md §Coding steps](02-rag-search.md#coding-steps-class-based-reference-implementation)).
  - `class RagSearchTool(Tool)` — thin `Tool` adapter:
    `__init__(pipeline: RagPipeline)`; `.run(query, k=None)` delegates
    to `pipeline.search()`. The richer `RagPipeline` orchestrator
    (rewriter → retrievers → fuser → reranker → mmr → graph → packer)
    lives in `core/rag_pipeline.py` — see [02-rag-search.md](02-rag-search.md).
- Config: `[embedding] backend = "local"`, `[index] backend = "numpy"`,
  and `[bm25] backend = "fastembed"` are the shipped defaults in
  `config/defaults.toml`; `ConfigLoader` selects the concrete
  `Embedder`, `VectorStore`, and `BM25Index` subclasses, and
  `CLI.__init__` instantiates them via `_build_embedder()` /
  `_build_store()` / `_build_bm25()`.
- Rewire: `WriteFileTool` and `RunShellTool` call
  `Indexer.update(changed)` after success.
- Exit test: with no API keys set, `python -m agent` still indexes a
  10k-file repo and `RagSearchTool.run(query=...)` returns top-k chunks.
  
**Step 10 — AST query tool** *(component [03])*

- Files: `tools/ast_query.py`
- Classes:
  - `class AstQueryTool(Tool)` — find defs/refs via tree-sitter.
- Exit test: query "find class Foo" returns the right file:line.

**Step 11 — Context budget** *(component [10])*

- Files: `core/budget.py`
- Classes:
  - `class ContextBudget` — `__init__(model, max_tokens, reserve=0)`,
    `.pack(system, history, chunks, memory) -> list[Message]`.
- Rewire: `AgentLoop.run()` calls `budget.pack(...)` before every
  `llm.chat(...)`.
- Exit test: oversized inputs are trimmed oldest-first; budget never
  exceeded.

**Step 12 — Memory** *(component [06])*

- Files: `memory/conversation.py`, `memory/notes.py`
- Classes:
  - `class ConversationMemory` — ring buffer of messages, JSONL backed.
  - `class NotesStore` — long-term JSONL append/query.
- DI into `AgentLoop`: `ConversationMemory`. Budget reads from it.
- Exit test: 20-turn session stays coherent across restarts of CLI.

### Stage C — Review, safety, observability

**Step 13 — Diff review** *(component [07])*

- Files: `review/diff_view.py`, `review/approval.py`, `tools/git_ops.py`
- Classes:
  - `class GitOpsTool(Tool)` — wraps `git diff` / `git stash` /
    `git commit` for use by the review flow.
  - `class DiffViewer` — renders via `delta`/`bat`. `__init__()`.
  - `class Approver` (ABC) → `CliApprover`, `VscodeApprover`.
    `__init__(viewer: DiffViewer)`, `.approve(diff) -> Decision`.
- Rewire: post-loop, before `git commit`, `Approver.approve(diff)`.

**Step 14 — Secret redaction** *(component [12])*

- Files: `llm/redact.py`, `llm/redacting_llm.py`
- Classes:
  - `class Redactor` in `redact.py` — regex/policy-based scrubber. `.scrub(payload)`.
  - `class RedactingLLM(LLMClient)` in `redacting_llm.py` — **decorator**
    wrapping any `LLMClient`; scrubs every outbound payload + log line.
- Rewire: `CLI` constructs `RedactingLLM(OpenAIClient(...))`.
- Exit test: a fake `sk-` token never reaches the wire.

**Step 15 — Streaming** *(component [13])*

- Files: `llm/streaming.py`
- Classes:
  - `class StreamingLLM(LLMClient)` — async iterator wrapper around
    another `LLMClient`. Emits token events.
- Exit test: tokens print as they arrive in the CLI.

**Step 16 — Telemetry & cost** *(component [14])*

- Files: `telemetry/logger.py`, `telemetry/cost.py`, `telemetry/tracer.py`
- Classes:
  - `class TelemetryLogger` — structured JSONL writer.
  - `class CostCalculator` — tokens × price table.
  - `class TracingLLM(LLMClient)` — decorator that times calls and
    writes to `TelemetryLogger`.
- Compose: `TracingLLM(RedactingLLM(OpenAIClient(...)))`.

**Step 17 — Eval harness** *(component [15])*

- Files: `evals/task.py`, `evals/runner.py`, `evals/report.py`,
  `evals/tasks/*.yaml`
- Classes:
  - `class EvalTask` in `task.py` — yaml-loaded spec (repo fixture,
    prompt, success check).
  - `class EvalRunner` in `runner.py` — `__init__(agent_factory:
    Callable[[], CLI])`, `.run_all() -> Report`.
  - `class Report` in `report.py` — pass-rate, per-task results, JSON
    serializer.
- Exit test: nightly job runs ≥10 tasks and prints a pass-rate.

### Stage D — Resilience & integrations

**Step 18 — Resilient LLM** *(component [16])*

- Files: `llm/resilient.py`
- Classes:
  - `class ResilientLLM(LLMClient)` — decorator: retry/backoff on
    429/5xx, context-overflow handling.
- Compose: outermost wrapper around the LLM stack.

**Step 19 — Model routing** *(component [17])*

- Files: `llm/routing.py`
- Classes:
  - `class ModelRouter(LLMClient)` — `__init__(cheap: LLMClient,
    strong: LLMClient, policy)`. Picks per-call.

**Step 20 — MCP integration** *(component [18])*

- Files: `integrations/mcp/client.py`, `integrations/mcp/adapter.py`,
  `integrations/mcp/registry.py`
- Classes:
  - `class McpClient` in `client.py` — speaks MCP protocol to one server.
  - `class McpToolAdapter(Tool)` in `adapter.py` — wraps a remote MCP
    tool as a local `Tool`.
  - `class McpRegistry` in `registry.py` — discovers servers and emits
    adapters into `ToolRegistry`.

**Step 21 — LSP integration** *(component [19])*

- Files: `integrations/lsp/client.py`, `integrations/lsp/enrich.py`
- Classes:
  - `class LspClient` — pyright/tsserver wrapper.
  - `class LspEnricher` — feeds go-to-def/find-refs results into
    `AstQueryTool`.

**Step 22 — Persistence & locking** *(component [20])*

- Files: `memory/session.py`, `memory/lock.py`
- Classes:
  - `class SessionStore` — save/load/resume sessions to
    `.agent/sessions/<id>.json`.
  - `class RepoLock` — `flock` on the repo; context manager.
- Rewire: `CLI` acquires `RepoLock` at startup; `AgentLoop` checkpoints
  via `SessionStore` after each turn.

### Stage E — UX & polish

**Step 23 — System prompt** *(component [21])*

- Files: `core/prompt.py`, `prompts/system.md`
- Classes:
  - `class SystemPrompt` — `__init__(template_path, version)`,
    `.render(context) -> str`.

**Step 24 — Planner** *(component [22])*

- Files: `core/planner.py`
- Classes:
  - `class Planner` — `__init__(llm: LLMClient)`,
    `.decompose(task) -> list[SubTask]`.
- Rewire: `AgentLoop.run(task)` may call `Planner.decompose(task)` and
  loop over subtasks.

**Step 25 — Config** *(component [23])*

- Files: `config/schema.py`, `config/load.py`, `config/defaults.toml`
- Classes:
  - `class AgentConfig` (pydantic model).
  - `class ConfigLoader` — merges `defaults.toml` + `.agent/config.toml`
    + env. `.load() -> AgentConfig`.
- Rewire: `CLI` instantiates `ConfigLoader().load()` first; passes
  config slices to every constructor.

**Step 26 — Permissions & .agentignore** *(component [24])*

- Files: `safety/permissions.py`, `safety/ignore.py`
- Classes:
  - `class PermissionPolicy` — per-tool allow/ask/deny.
  - `class IgnoreMatcher` — gitignore-syntax allow/deny per tool.
- Rewire: `SafetyGate.__init__(permissions, ignore)`.

**Step 27 — Prompt caching** *(component [25])*

- Files: `llm/cache.py`
- Classes:
  - `class PromptCache(LLMClient)` — decorator: marks cache breakpoints
    on system prompt + tool schemas.

**Step 28 — VS Code extension**

- Files: `extensions/vscode/src/extension.ts`
- Classes:
  - `class AgentExtension` — VS Code activation entry. Spawns the
    Python `CLI` as a subprocess and bridges the message bus to a
    `VscodeApprover` (from Step 13).

### Final composition (the wiring)

By Step 28, `cli.py` looks roughly like this:

```python
class CLI:
    def __init__(self, argv: list[str]) -> None:
        self._cfg = ConfigLoader().load()
        self._lock = RepoLock(self._cfg.repo_root)

        embedder = self._build_embedder()      # LocalEmbedder by default; OpenAI/Cohere if configured
        store    = self._build_store()         # NumpyCosineStore by default; Chroma/FAISS/Qdrant if configured
        bm25     = self._build_bm25().load()   # FastembedBM25Index by default; RankBM25Index if configured
        indexer  = Indexer(AstChunker(), embedder, store, bm25)

        sandbox = DockerSandbox(self._cfg.sandbox.image,
                                SandboxPolicy(**self._cfg.sandbox.limits))
        gate = SafetyGate(
            permissions=PermissionPolicy(self._cfg.permissions),
            ignore=IgnoreMatcher(self._cfg.repo_root / ".agentignore"),
        )

        tools = ToolRegistry([
            ReadFileTool(),
            SearchTool(),
            WriteFileTool(PatchApplier(self._cfg.repo_root), gate, indexer),
            RunShellTool(sandbox, gate, indexer),
            RagSearchTool(
                RagPipeline(
                    cfg=self._cfg.rag,
                    store=store, embedder=embedder, bm25=bm25,
                    # symbol_index / scip wired here too —
                    # see 02-rag-search.md §Step 8 for the full call.
                ),
            ),
            AstQueryTool(),
        ])
        McpRegistry(self._cfg.mcp).register_into(tools)

        base_llm: LLMClient = self._build_llm()           # default LocalLLMClient (free);
                                                          # AnthropicClient if ANTHROPIC_API_KEY set;
                                                          # OpenAIClient via [llm] backend = "openai".
                                                          # ModelRouter wraps cheap+strong when both available.
        llm = ResilientLLM(
            TracingLLM(
                RedactingLLM(
                    PromptCache(
                        StreamingLLM(base_llm)
                    ),
                    Redactor(),
                ),
                TelemetryLogger(self._cfg.logs_dir),
                CostCalculator(self._cfg.prices),
            )
        )

        self._loop = AgentLoop(
            llm=llm,
            tools=tools,
            gate=gate,
            memory=ConversationMemory(self._cfg.memory_dir),
            budget=ContextBudget(self._cfg.model, self._cfg.max_tokens),
            planner=Planner(llm),
            prompt=SystemPrompt(self._cfg.prompt_path, self._cfg.prompt_version),
            session=SessionStore(self._cfg.sessions_dir),
            approver=CliApprover(DiffViewer()),
            max_steps=self._cfg.max_steps,
        )

    def run(self) -> int:
        with self._lock:
            return self._loop.run_repl()

    def _build_embedder(self) -> Embedder:
        backend = self._cfg.embedding.backend  # "local" | "openai" | "cohere"
        if backend == "openai":
            return OpenAIEmbedder(self._cfg.embedding)
        if backend == "cohere":
            return CohereEmbedder(self._cfg.embedding)
        return LocalEmbedder(self._cfg.embedding)  # default — free, no key, no network

    def _build_store(self) -> VectorStore:
        backend = self._cfg.index.backend  # "numpy" | "chroma" | "faiss" | "qdrant"
        if backend == "chroma":
            return ChromaStore(self._cfg.index_dir)
        if backend == "faiss":
            return FaissStore(self._cfg.index_dir)
        if backend == "qdrant":
            return QdrantStore(self._cfg.index_dir)
        return NumpyCosineStore(self._cfg.index_dir)  # default — custom cosine similarity, no external DB

    def _build_bm25(self) -> BM25Index:
        backend = self._cfg.bm25.backend  # "fastembed" | "rank_bm25"
        if backend == "rank_bm25":
            return RankBM25Index()                    # zero-extra-dep fallback
        return FastembedBM25Index()                   # default — fastembed + Qdrant/bm25, free

    def _build_llm(self) -> LLMClient:
        backend = self._cfg.llm.backend  # "local" | "anthropic" | "openai" | "auto"
        if backend == "openai":
            return OpenAIClient(self._cfg.llm)
        if backend == "anthropic":
            return AnthropicClient(self._cfg.llm)
        if backend == "local":
            return LocalLLMClient(self._cfg.llm)      # explicit local
        # "auto" (default): prefer free local; fall back to Anthropic if a
        # key is set; never silently spend money the user didn't opt into.
        if os.environ.get("ANTHROPIC_API_KEY"):
            cheap  = LocalLLMClient(self._cfg.llm)
            strong = AnthropicClient(self._cfg.llm.with_model(self._cfg.llm.strong_model))
            return ModelRouter(cheap=cheap, strong=strong, policy=self._cfg.llm.routing)
        if os.environ.get("OPENAI_API_KEY"):
            cheap  = LocalLLMClient(self._cfg.llm)
            strong = OpenAIClient(self._cfg.llm.with_model(self._cfg.llm.strong_model))
            return ModelRouter(cheap=cheap, strong=strong, policy=self._cfg.llm.routing)
        return LocalLLMClient(self._cfg.llm)          # default — free, offline, zero spend
```

That single `__init__` is the **only** place wiring lives. Every class
above is independently testable by passing fakes through its constructor.



full aggent class diagram in a single unit [00--25.md]