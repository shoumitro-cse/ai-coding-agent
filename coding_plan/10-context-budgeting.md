# 10. Context budgeting → fit everything inside the window

> **Class contract** (see [README → OOP requirements](README.md#oop-requirements))
>
> | File | Class | Notes |
> |---|---|---|
> | `core/budget.py` | `ContextBudget` | `__init__(model, max_tokens, reserve=0)`, `.pack(system, history, chunks, memory) -> list[Message]` |
>
> `AgentLoop` calls `budget.pack(...)` before every `llm.complete(...)`.

Even a 200k-token model fills up fast: system prompt + tool schemas +
RAG chunks + AST + memory + tool results. You need a token-aware
packer or the agent silently drops the user's task.

> Related: [2. RAG search](02-rag-search.md), [6. Memory / context](06-memory-context.md), [9. Tool / function calling](09-tool-calling.md)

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

## 10.1 Count tokens

Use the model's own tokenizer. `tiktoken` for OpenAI, `anthropic`'s
SDK exposes a counter; for local models use the HF tokenizer.

```python
import tiktoken


class Tokenizer:
    """Wraps a model-specific encoder. Default = OpenAI cl100k."""

    def __init__(self, encoding: str = "cl100k_base"):
        self._enc = tiktoken.get_encoding(encoding)

    def count(self, text: str) -> int:
        return len(self._enc.encode(text))
```

## 10.2 Pack chunks under a budget

```python
class ChunkPacker:
    def __init__(self, tokenizer: Tokenizer, *, header_overhead: int = 20):
        self.tok, self.overhead = tokenizer, header_overhead

    def pack(self, chunks, budget: int) -> list[dict]:
        kept, used = [], 0
        for c in chunks:                          # already sorted by score
            cost = self.tok.count(c["content"]) + self.overhead
            if used + cost > budget:
                continue
            kept.append(c)
            used += cost
        return kept
```

## 10.3 Build the message list with reservations

```python
class MessageBuilder:
    def __init__(self, tokenizer: Tokenizer, packer: ChunkPacker, *,
                 model_window:   int = 200_000,
                 reply_reserve:  int =   4_000,
                 system_reserve: int =   2_000,
                 tools_reserve:  int =   1_500):
        self.tok, self.packer = tokenizer, packer
        self.window  = model_window
        self.reply   = reply_reserve
        self.system  = system_reserve
        self.tools   = tools_reserve

    def build(self, system_prompt, history, task, chunks,
              ast_summary, memory) -> list[dict]:
        available = self.window - self.reply - self.system - self.tools

        task_t = self.tok.count(task)
        hist_t = sum(self.tok.count(m["content"]) for m in history)
        mem_t  = self.tok.count(memory)
        ast_t  = self.tok.count(ast_summary)

        chunk_budget = max(0, available - task_t - hist_t - mem_t - ast_t)
        chunks = self.packer.pack(chunks, chunk_budget)

        return [
            {"role": "system", "content": system_prompt},
            *history,
            {"role": "user", "content":
                f"# Task\n{task}\n\n"
                f"# Memory\n{memory}\n\n"
                f"# AST\n{ast_summary}\n\n"
                f"# Retrieved chunks\n"
                f"{ContextFormatter().format([(c['score'], c) for c in chunks])}"
            },
        ]
```

## 10.4 Summarize old turns when full

When `hist_t` alone exceeds half the window, replace the oldest N
turns with a one-paragraph LLM-written summary.

```python
class HistoryCompactor:
    def __init__(self, client, *, keep_last: int = 6,
                 model: str = "claude-haiku-4"):
        self.client, self.keep_last, self.model = client, keep_last, model

    def compact(self, history: list[dict]) -> list[dict]:
        if len(history) <= self.keep_last:
            return history
        old, recent = history[:-self.keep_last], history[-self.keep_last:]
        summary = self.client.messages.create(
            model=self.model,
            messages=[{"role": "user",
                       "content": "Summarize this conversation in <300 words:\n"
                                  + "\n".join(m["content"] for m in old)}],
            max_tokens=400,
        ).content[0].text
        return [{"role": "system",
                 "content": f"[summary of earlier turns]\n{summary}"}] + recent
```

## 10.5 Pitfalls

```text
- Counting tokens with len()         → off by 3-5x; always use the tokenizer
- Forgetting tool schemas            → they live in EVERY request; reserve for them
- Summary loses critical detail      → keep the original task + last decision
                                       outside the summary
- Over-packing leaves no reply room  → REPLY_RESERVE is non-negotiable
- Different models, different windows → store window size per model in config
```

## Coding steps (class-based reference implementation)

**Default = free / offline:** `~4-chars-per-token` heuristic
(zero-dep, ~10% over-estimate vs cl100k). Paid upgrade = `tiktoken` /
model-native tokenizer when exact accounting matters (token billing,
tight 200k-context packing). Same `Tokenizer` ABC, one-line swap.

Context budgeting is **four cooperating classes** behind a single
`ContextBudget.pack(messages, extras)` entry point. Used by every
`Tool` that returns text and by the `RagPipeline` packer (§2.10).

### Step 0 — dataclasses

```python
@dataclass
class BudgetConfig:
    model_window:    int = 128_000
    output_reserve:  int = 4_000
    safety_pad:      int = 1_000
    tokenizer_kind:  str = "heuristic"   # "heuristic" | "tiktoken" | "native"

@dataclass
class PackedContext:
    messages:    list[dict]
    used_tokens: int
    dropped:     int
```

### Step 1 — `Tokenizer` ABC + free default

```python
class Tokenizer(ABC):
    @abstractmethod
    def count(self, text: str) -> int: ...

class HeuristicTokenizer(Tokenizer):
    """Default — free, zero-dep. ~4 chars per token."""
    def count(self, text: str) -> int: return max(1, len(text) // 4)

class TiktokenTokenizer(Tokenizer):
    """Opt-in — exact for OpenAI / cl100k models. `pip install tiktoken`."""
    def __init__(self, encoding: str = "cl100k_base"): ...
    def count(self, text: str) -> int: ...
```

### Step 2 — `MessageScorer`

```python
class MessageScorer:
    """Per-message keep score: system > tools > recent > older > stale."""
    def score(self, msg: dict, idx: int, total: int) -> float: ...
```

### Step 3 — `Compactor`

```python
class Compactor:
    """Replace runs of evicted middle turns with one rolling summary.
    Calls into Summariser from §6 when summarisation is needed."""
    def __init__(self, summariser): self.s = summariser
    def compact(self, dropped: list[dict]) -> dict: ...
```

### Step 4 — `ContextBudget` (orchestrator)

```python
class ContextBudget:
    """Pack messages + extras into the model window without overflow."""
    def __init__(self, cfg: BudgetConfig, tokenizer: Tokenizer | None = None,
                 compactor: Compactor | None = None):
        self.cfg  = cfg
        self.tok  = tokenizer or HeuristicTokenizer()
        self.comp = compactor
        self.scor = MessageScorer()
    def budget_tokens(self) -> int:
        return self.cfg.model_window - self.cfg.output_reserve - self.cfg.safety_pad
    def pack(self, messages: list[dict],
             extras: list[dict] = ()) -> PackedContext: ...
```

### Step 5 — wire it up

```python
# inside CLI.__init__  (per README §Final composition)
tok = HeuristicTokenizer() if self._cfg.budget.tokenizer_kind == "heuristic" \
      else TiktokenTokenizer(self._cfg.budget.encoding)
self.budget = ContextBudget(self._cfg.budget, tokenizer=tok,
                            compactor=Compactor(self.memory.sumry))   # §6
```

### Class-responsibility cheatsheet

| Class                 | Owns                                | Swap when                       |
|-----------------------|-------------------------------------|---------------------------------|
| `Tokenizer` (ABC)     | text → token count                  | exact accounting needed         |
| `HeuristicTokenizer`  | Free, zero-dep estimate             | — default                       |
| `TiktokenTokenizer`   | Exact cl100k counting               | OpenAI / GPT models             |
| `MessageScorer`       | Per-message keep priority           | Custom recency weights          |
| `Compactor`           | Roll dropped turns into one summary | Map-reduce summarisation        |
| `ContextBudget`       | Pack-to-window orchestration        | Streaming sliding-window mode   |

### Class diagram

```text
         ┌─────────────────┐
         │  ContextBudget   │  ── pack(messages, extras)
         └─┬─────┬──────┬─┘
           │     │      │
           ▼     ▼      ▼
      ┌────────┐ ┌──────────┐ ┌───────────┐
      │Tokenizer│ │MessageScor│ │ Compactor  │
      │ (heur/  │ │ (priority) │ │ (summary)  │ ══▶ Summariser (§6)
      │ tiktoken)│ └──────────┘ └───────────┘
      └────────┘

  Legend:  ◇── owns      ══▶ calls
```

