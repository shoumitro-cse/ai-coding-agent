# 6. Memory / context → remember previous steps

> **Class contract** (see [README → OOP requirements](README.md#oop-requirements))
>
> | File | Class | Notes |
> |---|---|---|
> | `memory/conversation.py` | `ConversationMemory` | short-term ring buffer, JSONL-backed |
> | `memory/notes.py` | `NotesStore` | long-term JSONL append/query |
> | `memory/session.py` | `SessionStore` | save/load/resume — see [20](20-persistence.md) |
>
> `ConversationMemory` is constructor-injected into `AgentLoop`.

Memory lets your agent recall earlier actions, files it read, and
decisions it made — so it doesn't repeat work or lose track.

> Related: [9. Tool / function calling](09-tool-calling.md), [10. Context budgeting](10-context-budgeting.md)

Two layers:

```text
Short-term  →  current conversation (messages, tool calls)
Long-term   →  facts saved across sessions (preferences, repo notes)
```

## 6.1 Simple in-memory store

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
        self.actions.append({"tool": tool, "args": args, "result": result})

    def recent_context(self, n: int = 10):
        return self.messages[-n:]
```

## 6.2 Persist long-term notes to disk

```python
import json
from pathlib import Path


class NotesStore:
    """Tiny JSON-backed key-value store for long-term agent notes."""

    def __init__(self, path: str = ".agent/memory.json"):
        self.path = Path(path)

    def save(self, notes: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(notes, indent=2), encoding="utf-8")

    def load(self) -> dict:
        if not self.path.exists():
            return {}
        return json.loads(self.path.read_text(encoding="utf-8"))
```

## 6.3 What it lets the agent answer

- "What file did we edit last?"
- "Which tests already passed?"
- "What did the user ask earlier?"

## 6.4 Pitfalls

```text
- Unbounded growth                  → see 10. context budgeting; compact
                                       old turns into a summary
- Persisting secrets                → run output through redact() (see 12)
                                       before saving
- Stale file snapshots              → invalidate when file_hash changes
                                       (see 1.6 reindex_changed)
```

## Coding steps (class-based reference implementation)

**Default = free / offline:** SQLite WAL at `.agent/memory.sqlite` for
short-term + episodic + scratch + facts; episodic recall uses the
free `LocalEmbedder` from §1.5.5 (`fastembed` ONNX, no PyTorch dep,
no network). Paid swap = pgvector / managed Mem0 backends behind the
same `MemoryStore` ABC.

Memory is **five cooperating classes** behind a single
`ConversationMemory.context_for(turn)` entry point.

### Step 0 — dataclasses

```python
@dataclass
class Turn:
    role: str; content: str; ts: float; tool: str | None = None

@dataclass
class MemoryConfig:
    db_path:        str = ".agent/memory.sqlite"
    short_window:   int = 12         # last N raw turns
    summary_every:  int = 8          # roll up after every N turns
    episodic_top_k: int = 5
```

### Step 1 — `ShortTermMemory`

```python
class ShortTermMemory:
    """Last N raw turns; ring buffer in SQLite."""
    def __init__(self, db, window: int): ...
    def append(self, t: Turn) -> None: ...
    def recent(self) -> list[Turn]: ...
```

### Step 2 — `Summariser`

```python
class Summariser:
    """LLM-driven rolling summary; called every N turns."""
    def __init__(self, llm: LLMClient): ...
    def summarise(self, turns: list[Turn]) -> str: ...
```

### Step 3 — `EpisodicMemory`

```python
class EpisodicMemory:
    """Embed every tool result + assistant turn; vector-search on demand.
    Default backend: LocalEmbedder + NumpyCosineStore (free, offline)."""
    def __init__(self, store: VectorStore, embedder: Embedder): ...
    def remember(self, t: Turn) -> None: ...
    def recall(self, query: str, k: int = 5) -> list[Turn]: ...
```

### Step 4 — `FactStore`

```python
class FactStore:
    """Pinned facts: “use 4-space indent”, repo root, project dialect, etc.
    Plain key/value table in SQLite; never auto-evicted."""
    def __init__(self, db): ...
    def get_all(self) -> dict[str, str]: ...
    def set(self, key: str, value: str) -> None: ...
```

### Step 5 — `ConversationMemory` (orchestrator)

```python
class ConversationMemory:
    """Composes short-term + summary + episodic + facts into the
    `messages` list every agent turn passes to the LLM."""
    def __init__(self, cfg: MemoryConfig, *, store: VectorStore,
                 embedder: Embedder, llm: LLMClient):
        self.short  = ShortTermMemory(self._db(cfg.db_path), cfg.short_window)
        self.epis   = EpisodicMemory(store, embedder)
        self.facts  = FactStore(self._db(cfg.db_path))
        self.sumry  = Summariser(llm)
        self.cfg    = cfg
    def append(self, t: Turn) -> None: ...
    def context_for(self, query: str) -> list[dict]: ...
```

### Step 6 — wire it up

```python
# inside CLI.__init__  (per README §Final composition)
self.memory = ConversationMemory(
    cfg      = self._cfg.memory,
    store    = self._build_store(),       # default NumpyCosineStore (§1.7)
    embedder = self._build_embedder(),    # default LocalEmbedder    (§1.5.5)
    llm      = self.base_llm,             # default LocalLLMClient
)
```

### Class-responsibility cheatsheet

| Class                | Owns                                     | Swap when                   |
|----------------------|------------------------------------------|-----------------------------|
| `ShortTermMemory`    | Ring buffer of raw turns                 | Multi-conversation tabs     |
| `Summariser`         | LLM-driven rolling summary               | Map-reduce summarisation    |
| `EpisodicMemory`     | Vector recall of past turns/tools        | pgvector / Mem0 backend     |
| `FactStore`          | Pinned key/value facts                   | Per-project fact namespaces |
| `ConversationMemory` | Compose all four into `messages`         | Multi-tenant memory         |

### Class diagram

```text
         ┌─────────────────────┐
         │  ConversationMemory │  ── facade / orchestrator
         └─┬───┬─────┬─────┬──┘
           │   │     │     │
           ▼   ▼     ▼     ▼
  ┌──────────┐ ┌──────────┐ ┌────────┐ ┌───────────┐
  │ShortTerm │ │Summariser│ │ Fact   │ │ Episodic   │
  │ (SQLite) │ │ (LLM)    │ │ Store  │ │ (embedder │
  └──────────┘ └──────────┘ └────────┘ │  +VStore)  │
                                  └───────────┘

  Legend:  ◇── owns / composes
```

