# 25. Prompt caching → 90% discount on repeated prefixes

> **Class contract** (see [README → OOP requirements](README.md#oop-requirements))
>
> | File | Class | Notes |
> |---|---|---|
> | `llm/cache.py` | `PromptCache(LLMClient)` | **decorator**; marks cache breakpoints on system prompt + tool schemas |
>
> Sits inside the LLM decorator stack near the base — see the final
> composition in [README → Final composition](README.md#final-composition-the-wiring).

The system prompt (§21), tool schemas (§9), and the indexed-code
chunks (§2) are mostly the same across every turn of a conversation.
Both Anthropic and OpenAI offer **prompt caching**: mark a prefix as
cacheable, get charged ~10% of normal input cost on subsequent calls
that reuse it.

For a multi-turn agent this is typically a **3–10× cost reduction**
with zero quality loss.

> Related: [9. Tool / function calling](09-tool-calling.md), [10. Context budgeting](10-context-budgeting.md), [14. Telemetry & cost](14-telemetry.md), [17. Model routing](17-model-routing.md), [21. System prompt](21-system-prompt.md)

```text
Message layout (cache-friendly):

[ system prompt          ]  ← static, cache here   ★
[ tool schemas           ]  ← static, cache here   ★
[ repo summary / AST     ]  ← changes per task, cache here ★
[ retrieved chunks (RAG) ]  ← changes per task
[ conversation history   ]  ← changes per turn
[ latest user message    ]  ← always fresh
```

Rule: anything **stable for many calls in a row** goes earlier; mark
the last stable item as the cache breakpoint.

## 25.1 Anthropic — `cache_control`

```python
class CachedMessageBuilder:
    def __init__(self, system_prompt: str, tools: list[dict],
                 formatter=format_context, history_blocks=history_blocks):
        self.system_prompt = system_prompt
        self.tools         = tools
        self._format       = formatter
        self._hist_blocks  = history_blocks

    def build(self, repo_summary, chunks, history, task) -> dict:
        return {
            "system": [
                {"type": "text", "text": self.system_prompt,
                 "cache_control": {"type": "ephemeral"}},          # ★ cached
            ],
            "tools": self.tools,           # tools are cached automatically
                                            # when "tool_choice" is unchanged
            "messages": [
                {"role": "user", "content": [
                    {"type": "text",
                     "text": f"# Repo summary\n{repo_summary}\n\n# AST\n...",
                     "cache_control": {"type": "ephemeral"}},      # ★ cached
                    {"type": "text",
                     "text": f"# Retrieved\n{self._format(chunks)}"},
                    *self._hist_blocks(history),
                    {"type": "text", "text": f"# Task\n{task}"},
                ]},
            ],
        }
```

Anthropic charges 1.25× normal input on the **write**, then 0.1× on
**reads**. Break-even after 2 reuses.

## 25.2 OpenAI — automatic

OpenAI auto-caches prompts ≥1024 tokens; you pay 0.5× input on cache
hits. No API change needed, but you must keep the **prefix
byte-identical** across calls.

## 25.3 Keeping prefixes stable

The number-one mistake: regenerating a "stable" prefix with subtle
diffs (e.g. random list order from a `set`) — every call becomes a
cache miss.

```text
- ✅ Sort dicts/lists deterministically before serializing
- ✅ Pin a prompt version (see 21.4); inject the version string,
     not a timestamp
- ✅ Build chunks in score order (already deterministic from §2)
- ❌ Don't include time.time(), uuid, or "current date" in the prefix
- ❌ Don't reformat the system prompt between calls
```

## 25.4 Cache-aware routing

If a task is small (<2k tokens), caching overhead isn't worth it.
Route via [17. Model routing](17-model-routing.md):

```python
class CachePolicy:
    def __init__(self, min_prefix_tokens: int = 2_048):
        self.min_prefix_tokens = min_prefix_tokens

    def should_cache(self, prefix_tokens: int) -> bool:
        return prefix_tokens >= self.min_prefix_tokens     # below this, write cost > savings
```

## 25.5 Telemetry hooks

Anthropic returns `usage.cache_read_input_tokens` and
`cache_creation_input_tokens`. OpenAI returns
`usage.prompt_tokens_details.cached_tokens`. Log both; without them,
[14. telemetry](14-telemetry.md) over-reports cost.

```python
class CacheAwareCostCalculator:
    def __init__(self, prices: dict[str, tuple[float, float]] = PRICES):
        self.prices = prices

    def cost(self, model: str, in_tok: int, out_tok: int,
             cache_read: int, cache_write: int) -> float:
        pin, pout = self.prices[model]
        hot  = cache_read  / 1_000_000 * pin * 0.10
        warm = cache_write / 1_000_000 * pin * 1.25
        cold = (in_tok - cache_read - cache_write) / 1_000_000 * pin
        return hot + warm + cold + (out_tok / 1_000_000 * pout)
```

## 25.6 Pitfalls

```text
- Non-deterministic prefix          → 0% cache hit; always sort + pin
- Cache TTL                          → Anthropic ephemeral cache lives ~5 min;
                                       long pauses kill the discount
- Per-conversation cache key         → caches don't cross conversations;
                                       reuse the same conversation id where
                                       possible
- Tool list edits                    → adding a tool invalidates the cache;
                                       batch tool changes between sessions
- Cache miss on first call           → expected; the first call PAYS for the
                                       write at 1.25× — only profit on call 2+
- Forgetting to verify               → assert response.usage.cache_read > 0
                                       in dev; alert if hit-rate < 50%
```

## Coding steps (class-based reference implementation)

**Default = free / offline:** local content-addressed cache on disk
(`.agent/cache/<sha256>` → response JSON). `PromptCache(LLMClient)` is a
decorator over **any** `LLMClient`, including the free `LocalLLMClient`.
Paid swap = native Anthropic prompt-caching API — auto-detected when
the inner client is `AnthropicClient` (sets `cache_control` breakpoints
on the system + tools blocks instead of disk-caching the response).

Prompt caching is **three cooperating classes** behind a single
`PromptCache(inner_llm).complete(messages)` decorator entry point.

### Step 0 — config

```python
@dataclass
class CacheConfig:
    backend:   str  = "disk"             # "disk" | "anthropic" | "auto"
    cache_dir: str  = ".agent/cache"
    ttl_sec:   int  = 300
```

### Step 1 — `DiskCache`

```python
class DiskCache:
    """sha256(prefix_bytes) → response JSON file. No daemon."""
    def __init__(self, cache_dir: str, ttl_sec: int):
        self.dir, self.ttl = Path(cache_dir), ttl_sec
        self.dir.mkdir(parents=True, exist_ok=True)
    def get(self, prefix: bytes) -> dict | None: ...
    def put(self, prefix: bytes, response: dict) -> None: ...
```

### Step 2 — `CacheKeyBuilder`

```python
class CacheKeyBuilder:
    """Extract the static prefix (system + tools + first N turns) so
    two messages that share a long stable prefix collide on the same
    sha. The history tail is excluded."""
    def prefix_for(self, messages: list[dict]) -> bytes: ...
```

### Step 3 — `PromptCache` (decorator)

```python
class PromptCache(LLMClient):
    """Wraps any `LLMClient`; transparent to callers (§9 loop)."""
    def __init__(self, inner: LLMClient, cfg: CacheConfig | None = None):
        cfg = cfg or CacheConfig()
        self._inner = inner
        self._key   = CacheKeyBuilder()
        self._disk  = DiskCache(cfg.cache_dir, cfg.ttl_sec) \
                      if cfg.backend in ("disk", "auto") else None
        self._native = (cfg.backend in ("anthropic", "auto")
                        and isinstance(inner, AnthropicClient))
    def complete(self, messages, **kw):
        if self._native:
            return self._inner.complete(self._mark_breakpoints(messages), **kw)
        prefix = self._key.prefix_for(messages)
        if (hit := self._disk.get(prefix)) is not None:
            return hit
        out = self._inner.complete(messages, **kw)
        self._disk.put(prefix, out)
        return out
```

### Step 4 — wire it up

Wiring lives in `CLI.__init__` (per [README §Final composition](README.md#final-composition-the-wiring))
— `PromptCache` sits in the standard decorator stack, innermost after
`StreamingLLM`:

```python
base_llm = self._build_llm()                           # default LocalLLMClient
llm      = ResilientLLM(                               # §16
              TracingLLM(                              # §14
                RedactingLLM(                          # §12
                  PromptCache(                         # §25  ← here
                    StreamingLLM(base_llm),            # §13
                    cfg=self._cfg.cache))))
```

### Class-responsibility cheatsheet

| Class             | Owns                                | Swap when                       |
|-------------------|-------------------------------------|---------------------------------|
| `CacheConfig`     | Backend + dir + TTL                 | Add Redis backend               |
| `DiskCache`       | sha256 → file storage               | Move to Redis / S3              |
| `CacheKeyBuilder` | Stable-prefix extraction            | Custom history-window logic     |
| `PromptCache`     | Decorator over any `LLMClient`      | Always-on (no decorator stack)  |

### Class diagram

```text
         ┌─────────────────┐
         │   PromptCache    │  ── decorator (LLMClient)
         └─┬──────┬──────┬─┘
           │      │      │ wraps
           ▼      ▼      ▼
   ┌────────┐  ┌────────────┐  ┌────────────┐
   │DiskCache│  │CacheKey    │  │ inner: any │
   │ (sha256)│  │ Builder    │  │  LLMClient │
   └────────┘  └────────────┘  └────────────┘
      OR
   ┌──────────────────────┐ (auto-detected when inner is
   │ native Anthropic       │  AnthropicClient — sets
   │ cache_control flags   │  cache_control on the system
   └──────────────────────┘  + tools blocks)

  Legend:  ◇── owns / composes
```

