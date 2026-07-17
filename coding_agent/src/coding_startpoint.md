# Reading the coding agent codebase

A guided tour for understanding this repo end-to-end. Read top-down — each
section calls into the next, mirroring how a request actually executes.


## Top-down map file

| #   | File                                                                                                                                    | What you learn                                                                                                                |
| --- | --------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| 1   | [agent/cli.py](agent/cli.py)                                                                                                    | 
All flags, how everything is wired together. The single source of truth for "what runs when".                                 |

| 2   | [agent/config/](agent/config)                                                                                                   | `MemoryConfig`, `SafetyConfig`, `LLMConfig`, etc. Read these next so the dataclasses you'll see everywhere make sense.        |

| 3   | [agent/llm/base.py](agent/llm/base.py)                                                                                          | `Message`, `ToolCall`, `BaseLLM` interface. The protocol every client implements.                                             |

| 4   | [agent/llm/anthropic_client.py](agent/llm/anthropic_client.py), [local_client.py](agent/llm/local_client.py)                | One concrete provider, plus the decorator chain (`Streaming → Tracing → Redacting → PromptCache → Resilient`).                |

| 5   | [agent/core/loop.py](agent/core/loop.py)                                                                                        | The agent loop: `_pack` → `llm.chat` → tool dispatch → repeat. ~80% of behavior lives here.                                   |

| 6   | [agent/tools/registry.py](agent/tools/registry.py)                                                                              | How tools register, schemas dedupe, and how `loop.py` invokes them.                                                           |

| 7   | [agent/tools/](agent/tools)                                                                                                     | One file per tool (`read_file`, `rag_search`, `edit_*`, `run_shell`, …). Skim names, deep-read only the ones you care about.  |

| 8   | [agent/patch/gates.py](agent/patch/gates.py)                                                                                    | `gate_syntax`, `gate_lint`, `gate_typecheck`, `gate_path_allow`. Every edit goes through these.                               |

| 9   | [agent/rag/](agent/rag)                                                                                                         | Indexer → retriever → reranker → MMR → graph. Read in that order.                                                             |

| 10  | [agent/memory/conversation.py](agent/memory/conversation.py)                                                                    | JSONL ring buffer + the four §6 sub-stores.                                                                                   |

| 11  | [prompts/system.md](prompts/system.md)                                                                                                  | The behavior contract the model is held to.                                                                                   |


## Top-down map (one-pass reading order)

Read these in order. Each step builds on the previous one and matches how a
real request flows through the code.

### Stage A — Boot & config (start here)

1. **[agent/cli.py](agent/cli.py)** — every CLI flag and how the whole
   system is wired together. The single source of truth for "what runs when".
2. **[agent/config/](agent/config)** — `MemoryConfig`, `SafetyConfig`,
   `LLMConfig`, etc. Read these so the dataclasses passed everywhere make sense.

### Stage B — Talking to the model

3. **[agent/llm/base.py](agent/llm/base.py)** — `Message`, `ToolCall`,
   `BaseLLM`. The protocol every client implements.
4. **[agent/llm/anthropic_client.py](agent/llm/anthropic_client.py)**
   and **[local_client.py](agent/llm/local_client.py)** — one concrete
   provider plus the decorator chain
   (`Streaming → Tracing → Redacting → PromptCache → Resilient`).

### Stage C — The heart: the loop

5. **[agent/core/loop.py](agent/core/loop.py)** — the agent loop:
   `_pack` → `llm.chat` → tool dispatch → repeat. **~80% of the behavior
   lives here. If you only read one file, read this one.**

### Stage D — Tools (what the model can do)

6. **[agent/tools/registry.py](agent/tools/registry.py)** — how tools
   register, how schemas dedupe, how `loop.py` invokes them.
7. **[agent/tools/](agent/tools)** — one file per tool (`read_file`,
   `rag_search`, `edit_*`, `run_shell`, …). Skim the names; deep-read only
   the ones you care about.
8. **[agent/patch/gates.py](agent/patch/gates.py)** — `gate_syntax`,
   `gate_lint`, `gate_typecheck`, `gate_path_allow`. Every edit passes through
   these before touching disk.

### Stage E — Retrieval & memory

9. **[agent/rag/](agent/rag)** — read in this order:
   indexer → retriever → reranker → MMR → graph.
10. **[agent/memory/conversation.py](agent/memory/conversation.py)** —
    JSONL ring buffer plus the four §6 sub-stores.

### Stage F — The contract

11. **[prompts/system.md](prompts/system.md)** — the behavior rules the model
    is held to at runtime.

## Three tricks that make it click

1. **Follow one query end-to-end with the debugger.** Set a breakpoint in
   `AgentLoop.run`, run any `agent_run "..."` command, and step until you see
   the first `llm.chat` event in `.agent/logs/telemetry.jsonl`. You'll see
   exactly which tools fire and in what order.
2. **Read the tests for any module before the module itself.**
   [tests/unit/](tests/unit) names mirror `agent/` 1:1. The tests show the
   expected shape of inputs/outputs in 5 lines — faster than reading the
   implementation.
3. **Use the plan docs as a table of contents.**
   [../plan/README.md](../plan/README.md) lists 25 numbered specs
   (`01-code-indexing`, `02-rag-search`, …). Each one maps to a folder under
   `agent/`. If you only need to understand RAG, read `02-rag-search.md` +
   `agent/rag/` and skip the rest.

## Mental model in one sentence

> A loop in [agent/core/loop.py](agent/core/loop.py) repeatedly:
> **packs** memory + history under a token budget → calls a **decorated LLM**
> → if the model returns `tool_use`, dispatches via the **ToolRegistry**
> (gated by **patch/gates** for edits) → appends results to memory → goes
> around again until the model answers or `max_steps` runs out.

Everything else is a decorator, a sub-store, or a tool plugged into that loop.
