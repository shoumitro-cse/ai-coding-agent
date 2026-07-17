# 00. Full agent class diagram (single unit)

One picture of every class declared in files [01](01-code-indexing.md)–[25](25-prompt-caching.md),
how it slots into [`CLI.__init__`](README.md#final-composition-the-wiring),
and which decorator / ABC / Tool family it belongs to.

> **How to read this file**
>
> - Every numbered component (1–25) appears as exactly **one row** below
>   with its primary class name (the one the README contract pins).
> - Then a single ASCII class diagram shows every class and its
>   composition / inheritance edges.
> - Finally, three drill-down diagrams (LLM stack, RAG/index, sandbox + safety)
>   zoom into the busiest sub-systems.

> Related: [README §OOP requirements](README.md#oop-requirements),
> [README §Final composition (the wiring)](README.md#final-composition-the-wiring),
> [26. Class-structure audit](26-class-audit.md) — the CI gate that
> keeps this picture in sync with the per-file specs.

---

## 0.1 One-line class roster (per component)

| #  | File | Primary class                            | ABC / parent              | Lives in (`src/agent/…`)                |
|----|------|----------------------------------------|---------------------------|-----------------------------------------|
| 01 | [Code indexing](01-code-indexing.md)            | `Indexer` (+ `AstChunker`, `Embedder` ABC, `VectorStore` ABC, `BM25Index` ABC) | —                | `index/reindex.py` + siblings           |
| 02 | [RAG search](02-rag-search.md)                  | `RagPipeline` (+ `RagSearchTool(Tool)`)                | —                | `core/rag_pipeline.py`, `tools/rag_search.py` |
| 03 | [AST parsing](03-ast-parsing.md)                | `AstService` (+ `FileParser`, `SymbolIndex`, `AstCache`) | —              | `tools/ast_query.py`, `index/chunker.py` |
| 04 | [Patch editing](04-patch-editing.md)            | `PatchApplier` (+ `EditTransaction`, `PatchValidator`) | —                | `patch/apply.py`                        |
| 05 | [Terminal execution](05-terminal-execution.md)  | `RunShellTool(Tool)` (+ `PtyRunner`, `EnvSanitiser`)   | `Tool`           | `tools/run_shell.py`                    |
| 06 | [Memory / context](06-memory-context.md)        | `ConversationMemory` (+ `ShortTermMemory`, `Summariser`, `EpisodicMemory`) | —      | `memory/conversation.py`                |
| 07 | [Git diff review](07-git-diff-review.md)        | `DiffViewer` (+ `GitDiff`, `UnifiedDiffer`, `DiffRenderer`) | —           | `review/diff_view.py`                   |
| 08 | [Safety limits](08-safety-limits.md)            | `SafetyGate` (+ `PathPolicy`, `CommandPolicy`, `RateLimiter`, `AuditLog`) | —     | `safety/gate.py`                        |
| 09 | [Tool / function calling](09-tool-calling.md)   | `ToolRegistry` + `Tool` (ABC) (+ `ArgValidator`, `ToolDispatcher`)         | —     | `tools/registry.py`, `tools/base.py`    |
| 10 | [Context budgeting](10-context-budgeting.md)    | `ContextBudget` (+ `Tokenizer` ABC, `MessageScorer`, `Compactor`)          | —     | `core/budget.py`                        |
| 11 | [Sandboxed execution](11-sandboxed-execution.md)| `SandboxedShellTool(Tool)` + `Sandbox` ABC (`Local`, `Docker`)             | `Tool` | `sandbox/*.py`, `tools/run_shell.py`    |
| 12 | [Secret redaction](12-secret-redaction.md)      | `RedactingLLM(LLMClient)` + `Redactor` + `RedactorBackend` ABC             | `LLMClient` | `llm/redacting_llm.py`            |
| 13 | [Streaming output](13-streaming.md)             | `StreamingLLM(LLMClient)` (+ `SsePump`, `EventDecoder`, `Throttler`)       | `LLMClient` | `llm/streaming.py`                |
| 14 | [Telemetry & cost](14-telemetry.md)             | `TelemetryLogger` + `TracingLLM(LLMClient)` + `SpanCollector` ABC          | `LLMClient` | `telemetry/logger.py`, `telemetry/tracer.py` |
| 15 | [Eval harness](15-eval-harness.md)              | `EvalRunner` + `Scorer` ABC + `EvalReporter` ABC                           | —     | `evals/runner.py`                       |
| 16 | [API error handling](16-api-errors.md)          | `ResilientLLM(LLMClient)` (+ `RetryRunner`, `BackoffPolicy`, `CircuitBreaker`) | `LLMClient` | `llm/resilient.py`            |
| 17 | [Model routing](17-model-routing.md)            | `ModelRouter(LLMClient)` (+ `Classifier`, `BudgetGuard`, `CostMeter`)      | `LLMClient` | `llm/routing.py`                  |
| 18 | [MCP integration](18-mcp.md)                    | `McpRegistry` + `McpClient` + `McpToolAdapter(Tool)`                       | `Tool` | `integrations/mcp/*.py`               |
| 19 | [LSP integration](19-lsp.md)                    | `LspClient` (+ `LspSession`, `LspServerSpec`)                              | —     | `integrations/lsp/client.py`            |
| 20 | [Persistence & concurrency](20-persistence.md)  | `SessionStore` + `RepoLock` (+ `SessionCheckpoint`)                        | —     | `memory/session.py`, `memory/lock.py`   |
| 21 | [System prompt](21-system-prompt.md)            | `SystemPrompt` (+ `PromptTemplate`, `PromptContext`)                       | —     | `core/prompt.py`                        |
| 22 | [Planning & decomposition](22-planning.md)      | `Planner` (+ `PlanValidator`, `PlanExecutor`, `Plan`/`SubTask`)            | —     | `core/planner.py`                       |
| 23 | [Configuration](23-config.md)                   | `ConfigLoader` + `AgentConfig` (+ `TomlLoader`, `EnvOverrides`)            | —     | `config/load.py`, `config/schema.py`    |
| 24 | [Permissions & .agentignore](24-permissions.md) | `PermissionPolicy` (+ `RuleMatcher`, `AgentignoreMatcher`, `PermissionRule`) | —   | `safety/permissions.py`, `safety/ignore.py` |
| 25 | [Prompt caching](25-prompt-caching.md)          | `PromptCache(LLMClient)` (+ `DiskCache`, `CacheKeyBuilder`)                | `LLMClient` | `llm/cache.py`                    |

Two more classes belong to the picture but aren't numbered components:

|    | File | Class            | Role                                                     |
|----|------|------------------|----------------------------------------------------------|
| ★  | `cli.py`     | **`CLI`**         | Composition root — the only place wiring lives           |
| ★  | `core/loop.py` | **`AgentLoop`** | The ~30-line heart; everything else is injected into it  |

---

## 0.2 Single unified class diagram

Top-to-bottom is **construction order** (what `CLI.__init__` builds first
ends up at the top). Composition arrows (`──►`) flow toward the
collaborator that **owns / contains** the dependency.

```text
                                    ┌─────────────────────────────┐
                                    │            CLI              │  ★ composition root
                                    │   (cli.py — only place      │     argv → config → wire all
                                    │    wiring lives)            │
                                    └──────────────┬──────────────┘
                                                   │ builds + injects
       ┌───────────────────────────────────────────┼───────────────────────────────────────────┐
       │                                           │                                           │
       ▼                                           ▼                                           ▼
┌───────────────────┐               ┌───────────────────────────────┐              ┌───────────────────────┐
│   ConfigLoader    │  [23]         │           AgentLoop           │  ★          │      RepoLock         │  [20]
│   AgentConfig     │ ──►reads      │   (core/loop.py — the heart)  │              │  flock context mgr    │
│   TomlLoader      │   defaults    │   .run(task) → bounded loop   │              └───────────────────────┘
│   EnvOverrides    │   .toml +     │                               │              ┌───────────────────────┐
└───────────────────┘   env-vars    │   injected dependencies ▼     │  ──►persist  │     SessionStore      │  [20]
                                    └──┬─────┬─────┬─────┬─────┬───┘              │  + SessionCheckpoint  │
                                       │     │     │     │     │                  └───────────────────────┘
                                       │     │     │     │     │
        ┌──────────────────────────────┘     │     │     │     └──────────────────────────────┐
        │                                    │     │     │                                    │
        ▼                                    ▼     ▼     ▼                                    ▼
┌────────────────────┐         ┌─────────────────┐ ┌───────────────────┐         ┌──────────────────────┐
│   LLM stack        │         │   ToolRegistry  │ │   SafetyGate      │  [08]    │  ConversationMemory  │  [06]
│   (see §0.3)       │         │   + Tool (ABC)  │ │  PathPolicy       │          │   ShortTermMemory    │
│   ResilientLLM ►   │         │   ArgValidator  │ │  CommandPolicy    │ ──►uses  │   Summariser         │
│   ModelRouter ►    │         │   Dispatcher    │ │  RateLimiter      │          │   EpisodicMemory     │
│   TracingLLM ►     │         │                 │ │  AuditLog         │          │   FactStore          │
│   RedactingLLM ►   │         │   (see §0.5)    │ │                   │          └──────────────────────┘
│   PromptCache ►    │         │                 │ │   PermissionPolicy│  [24]    ┌──────────────────────┐
│   StreamingLLM ►   │         │                 │ │   RuleMatcher     │          │     Planner          │  [22]
│   LocalLLMClient   │         │                 │ │   AgentignoreM.   │          │   PlanValidator      │
│   (default, free)  │         │                 │ └───────────────────┘          │   PlanExecutor       │
└────────────────────┘         └────────┬────────┘                                │   Plan / SubTask     │
                                        │ holds N tools                          └──────────────────────┘
                                        ▼                                        ┌──────────────────────┐
   ┌──────────┬────────────┬──────────┬────────────┬───────────────┐             │     SystemPrompt     │  [21]
   │          │            │          │            │               │             │   PromptTemplate     │
   ▼          ▼            ▼          ▼            ▼               ▼             │   PromptContext      │
┌──────┐ ┌─────────┐ ┌──────────┐ ┌──────────┐ ┌────────────┐ ┌────────────┐    └──────────────────────┘
│Read  │ │WriteFile│ │RunShell  │ │RagSearch │ │AstQueryTool│ │McpToolAdapt│    ┌──────────────────────┐
│File  │ │Tool [04]│ │Tool [05] │ │Tool [02] │ │   [03]     │ │   (Tool)   │    │   ContextBudget      │  [10]
│Tool  │ │ uses    │ │ uses     │ │ uses     │ │ uses       │ │   [18]     │    │   Tokenizer (ABC)    │
└──────┘ │ Patch   │ │ Sandbox  │ │ Rag      │ │ AstService │ │   wraps    │    │   MessageScorer      │
         │ Applier │ │ + gate   │ │ Pipeline │ │            │ │ McpClient  │    │   Compactor          │
         └─────────┘ └────┬─────┘ └────┬─────┘ └────────────┘ └────────────┘    └──────────────────────┘
                          │            │
                          ▼            ▼
                  ┌────────────┐  ┌──────────────────┐
                  │ Sandbox    │  │   RagPipeline    │  [02]
                  │  (ABC)     │  │   (orchestrator) │
                  │ Local /    │  │   rewriter →     │
                  │ Docker     │  │   retrievers →   │
                  │ [11]       │  │   fuser →        │
                  └────────────┘  │   reranker →     │
                                  │   mmr → graph →  │
                                  │   packer         │
                                  └────────┬─────────┘
                                           │ owns
                       ┌───────────────────┼───────────────────┐
                       ▼                   ▼                   ▼
              ┌────────────────┐  ┌────────────────┐  ┌─────────────────┐
              │  VectorStore   │  │   BM25Index    │  │    Embedder     │
              │   (ABC)        │  │    (ABC)       │  │     (ABC)       │
              │                │  │                │  │                 │
              │ NumpyCosine ★  │  │ Fastembed ★    │  │ Local ★         │  [01]
              │ Chroma         │  │ RankBM25       │  │ OpenAI / Cohere │
              │ Faiss / Qdrant │  │                │  │                 │
              └────────────────┘  └────────────────┘  └─────────────────┘
                       ▲                   ▲                   ▲
                       └─────── owned by ──┴─── Indexer ───────┘  [01]
                                            (index/reindex.py
                                             + AstChunker [03])

  Cross-cutting (no boxes — they wrap every relevant edge above)
  ─────────────────────────────────────────────────────────────
   [12] Redactor / RedactingLLM       — every outbound LLM payload + log line
   [14] TelemetryLogger / TracingLLM  — every LLM + tool span
   [15] EvalRunner                    — runs the whole CLI in CI
   [16] ResilientLLM                  — outermost LLM decorator
   [19] LspClient (+ LspEnricher)     — feeds extra symbols into AstService
   [07] DiffViewer + Approver         — used by post-loop git-commit phase

  Legend
  ──────
   ┌──┐  class box        (label = class name + component number in [..])
   ▼/►   "owns / contains" (composition, points at collaborator)
   ABC   abstract base class — concretes listed below it (★ = default, free)
   ★     project-wide marker for the free / offline default backend
```

---

## 0.3 LLM decorator stack (drill-down)

The single `llm` field on `AgentLoop` is built by **stacking 6 decorators**
around one base `LLMClient` concrete. From innermost (closest to the wire)
to outermost (first to see a call):

```text
              ┌────────────────────────┐
   call ───►  │     ResilientLLM       │  [16]   retry / backoff / circuit-break
              └───────────┬────────────┘
                          ▼
              ┌────────────────────────┐
              │      ModelRouter       │  [17]   cheap-vs-strong (only if both available)
              └───────────┬────────────┘
                          ▼
              ┌────────────────────────┐
              │      TracingLLM        │  [14]   spans + cost meter → TelemetryLogger
              └───────────┬────────────┘
                          ▼
              ┌────────────────────────┐
              │     RedactingLLM       │  [12]   Redactor scrubs payload + log
              └───────────┬────────────┘
                          ▼
              ┌────────────────────────┐
              │      PromptCache       │  [25]   sha256-keyed disk cache of prefixes
              └───────────┬────────────┘
                          ▼
              ┌────────────────────────┐
              │     StreamingLLM       │  [13]   token iterator (.stream())
              └───────────┬────────────┘
                          ▼
              ┌────────────────────────┐
              │   base = LocalLLMClient│  ★ default — free (Ollama / llama.cpp / vLLM)
              │   or AnthropicClient    │  paid fallback when ANTHROPIC_API_KEY set
              │   or OpenAIClient       │  opt-in via [llm] backend = "openai"
              └────────────────────────┘

   All seven implement the same `LLMClient` ABC — anyone can be tested in isolation.
   Built once in CLI._build_llm() ; injected as `llm=` into AgentLoop.
```

---

## 0.4 RAG / index sub-system (drill-down)

```text
                      ┌────────────────────────────┐
                      │        RagPipeline         │  [02]   orchestrator
                      │  cfg=RagConfig             │
                      │  .search(query) → Hits     │
                      └──────────────┬─────────────┘
                                     │ owns
   ┌──────────────┬──────────────┬───┴────────────┬───────────────┬─────────────┐
   ▼              ▼              ▼                ▼               ▼             ▼
┌────────┐  ┌──────────┐  ┌─────────────┐  ┌─────────────┐  ┌──────────┐  ┌──────────┐
│Rewriter│  │ Embedder │  │ VectorStore │  │  BM25Index  │  │ Reranker │  │   MMR    │
│ (LLM)  │  │  (ABC)   │  │   (ABC)     │  │   (ABC)     │  │ (cross-  │  │ diversify│
│        │  │  Local ★ │  │ NumpyCos. ★ │  │ Fastembed ★ │  │  encoder │  │          │
└────────┘  └──────────┘  └─────────────┘  └─────────────┘  │  bge-v2) │  └──────────┘
                                                            └──────────┘
                                                                  │
                                                                  ▼
                                                          ┌──────────────┐
                                                          │ GraphFanout  │  symbol-graph
                                                          │  (uses       │  expansion
                                                          │  AstService) │
                                                          └──────────────┘

           Built once in CLI.__init__ via _build_embedder() / _build_store() /
           _build_bm25(). Wrapped by RagSearchTool(Tool) for the agent loop.

           Indexer (index/reindex.py) co-owns the same store + bm25 + embedder
           so .update(changed_paths) keeps dense + sparse in sync after every
           successful WriteFileTool / RunShellTool call.
```

---

## 0.5 Tools + safety + sandbox (drill-down)

```text
                       ┌─────────────────────────────┐
                       │        AgentLoop            │  ★
                       │   asks ToolRegistry to      │
                       │   .dispatch(name, args)     │
                       └──────────────┬──────────────┘
                                      │
                                      ▼
                       ┌─────────────────────────────┐
                       │       ToolRegistry          │  [09]
                       │   dict[str, Tool]           │
                       │   + ArgValidator            │
                       │   + ToolDispatcher          │
                       └─┬─────┬─────┬─────┬─────┬───┘
                         │     │     │     │     │
                         ▼     ▼     ▼     ▼     ▼
                  ┌──────────────────────────────────┐
                  │            Tool (ABC)            │  [09]
                  │   .name / .schema / .run(**kw)   │
                  └─┬───────┬───────┬───────┬───────┬┘
                    │       │       │       │       │
                    ▼       ▼       ▼       ▼       ▼
             ┌─────────┐ ┌────────┐ ┌────────┐ ┌────────┐ ┌─────────────┐
             │ReadFile │ │Search  │ │WriteFile│ │RunShell│ │McpToolAdapt │
             │Tool     │ │Tool    │ │Tool[04] │ │Tool[05]│ │  [18]       │
             │         │ │(rg)    │ │ uses    │ │ uses   │ │ wraps remote│
             │         │ │        │ │ Patch-  │ │ Sandbox│ │ McpClient   │
             │         │ │        │ │ Applier │ │        │ │             │
             └─────────┘ └────────┘ └────┬────┘ └────┬───┘ └─────────────┘
                                         │           │
                                         │           ▼
                                         │     ┌──────────────────┐
                                         │     │  Sandbox (ABC)   │  [11]
                                         │     │   LocalSandbox ★ │
                                         │     │   DockerSandbox  │
                                         │     └──────────────────┘
                                         │           │
                                         └─────┬─────┘
                                               ▼
                                      ┌────────────────────────┐
                                      │      SafetyGate        │  [08]
                                      │   PathPolicy           │
                                      │   CommandPolicy        │
                                      │   RateLimiter          │
                                      │   AuditLog             │
                                      │                        │  ──► uses
                                      │   PermissionPolicy [24]│      RuleMatcher
                                      │                        │      AgentignoreMatcher
                                      └────────────────────────┘

           Both write paths AND command paths flow through the same gate +
           permissions before any FS / process side-effect.
```

---

## 0.6 Class-construction order (matches `CLI.__init__`)

The reading order of the README's [Final composition](README.md#final-composition-the-wiring)
snippet, expressed as a strict topological sort:

```text
 1. ConfigLoader().load()                 → AgentConfig                          [23]
 2. RepoLock(cfg.repo_root)                                                      [20]
 3. _build_embedder()                     → LocalEmbedder ★  (or OpenAI/Cohere)  [01]
 4. _build_store()                        → NumpyCosineStore ★ (or Chroma/…)    [01]
 5. _build_bm25().load()                  → FastembedBM25Index ★ (or RankBM25)  [01]
 6. Indexer(AstChunker, embedder, store, bm25)                                  [01]+[03]
 7. SandboxPolicy → DockerSandbox / LocalSandbox ★                              [11]
 8. PermissionPolicy + IgnoreMatcher       → SafetyGate                         [08]+[24]
 9. ToolRegistry([                                                              [09]
       ReadFileTool, SearchTool,
       WriteFileTool(PatchApplier, gate, indexer),                              [04]
       RunShellTool(sandbox, gate, indexer),                                    [05]
       RagSearchTool(RagPipeline(cfg, store, embedder, bm25, …)),               [02]
       AstQueryTool(AstService),                                                [03]
   ])
10. McpRegistry(cfg.mcp).register_into(tools)                                   [18]
11. _build_llm() → base LLMClient (LocalLLMClient ★ / Anthropic / OpenAI / Router) [17]
12. Stack the 6 decorators (innermost → outermost):
       StreamingLLM → PromptCache → RedactingLLM(Redactor) →                    [13][25][12]
       TracingLLM(TelemetryLogger, CostCalculator) →                            [14]
       (ModelRouter optional) → ResilientLLM                                    [17][16]
13. AgentLoop(llm, tools, gate,                                                 ★
              memory       = ConversationMemory,                                [06]
              budget       = ContextBudget(Tokenizer, MessageScorer),           [10]
              planner      = Planner(llm),                                      [22]
              prompt       = SystemPrompt,                                      [21]
              session      = SessionStore,                                      [20]
              approver     = CliApprover(DiffViewer),                           [07]
              max_steps    = cfg.max_steps)
14. CLI.run() → with self._lock: self._loop.run_repl()
```

That's the full agent in **one read**: 25 component classes + `CLI` +
`AgentLoop`, every edge labelled, every default annotated with **★** so a
reader can spot the zero-spend offline path at a glance.
