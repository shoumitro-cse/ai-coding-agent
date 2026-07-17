# 13. Streaming output → token-by-token UX

> **Class contract** (see [README → OOP requirements](README.md#oop-requirements))
>
> | File | Class | Notes |
> |---|---|---|
> | `llm/streaming.py` | `StreamingLLM(LLMClient)` | async iterator wrapper around another `LLMClient`; emits token events |
>
> Async lives **only** here — the rest of the agent stays sync.

Without streaming, the user stares at a blank screen for 30s while the
LLM finishes. Streaming makes the agent feel 10× faster even when
total latency is identical.

> Related: [9. Tool / function calling](09-tool-calling.md), [14. Telemetry & cost](14-telemetry.md)

```text
LLM API (stream=True)
  ↓
Iterate events  →  text deltas, tool_use deltas, stop events
  ↓
Render to terminal / VS Code webview as they arrive
  ↓
On stop_reason == "tool_use" → execute tool, then re-stream
```

## 13.1 Anthropic-style streaming

```python
class AnthropicStreamer:
    def __init__(self, client, *, model: str = "claude-sonnet-4",
                 max_tokens: int = 4000):
        self.client, self.model, self.max_tokens = client, model, max_tokens

    def step(self, messages: list[dict], tools: list[dict]):
        text_buf, tool_calls = [], []
        with self.client.messages.stream(
            model=self.model, messages=messages,
            tools=tools, max_tokens=self.max_tokens,
        ) as stream:
            for event in stream:
                if event.type == "content_block_delta":
                    if event.delta.type == "text_delta":
                        print(event.delta.text, end="", flush=True)
                        text_buf.append(event.delta.text)
                    elif event.delta.type == "input_json_delta":
                        # accumulate tool args; final JSON arrives at block_stop
                        pass
            return stream.get_final_message()
```

## 13.2 OpenAI-style streaming

```python
stream = client.chat.completions.create(
    model="gpt-4.1", messages=messages, tools=tools, stream=True,
)
for chunk in stream:
    delta = chunk.choices[0].delta
    if delta.content:
        print(delta.content, end="", flush=True)
```

## 13.3 Pitfalls

```text
- Tool args arrive in fragments      → buffer until block_stop, then parse
- Network drop mid-stream            → wrap in retry (see 16)
- Stdout buffering                    → flush=True or sys.stdout.reconfigure
- VS Code webview                     → post a message per delta, not per token
                                        (batch every ~50ms to avoid jank)
- Cancellation                        → user hits Esc → close stream + abort
                                        any in-flight tool call
```

## Coding steps (class-based reference implementation)

**Default = free / offline:** stdlib SSE iterator over the free
`LocalLLMClient` (Ollama's `/api/chat` already streams JSON-lines).
Paid swap = native Anthropic / OpenAI streaming SDK — same
`StreamEvent` shape, transparent to UI callers.

Streaming is **four cooperating classes** behind a single
`StreamingLLM(inner).stream(messages)` decorator. Sits in the standard
LLM decorator stack (see [README §Final composition](README.md#final-composition-the-wiring)).

### Step 0 — dataclasses

```python
@dataclass
class StreamEvent:
    """One token / tool-call delta / end-of-stream marker."""
    kind:    str               # "token" | "tool_call" | "tool_result" | "done" | "error"
    text:    str | None = None
    tool:    ToolCall | None = None
    error:   str | None = None

@dataclass
class StreamConfig:
    flush_every_ms: int = 50
    abort_on_token: str | None = None      # e.g. user-typed "stop"
```

### Step 1 — `SsePump`

```python
class SsePump:
    """Read SSE / JSON-line stream from any HTTP backend; yield bytes."""
    def __init__(self, response): self._r = response
    def __iter__(self): ...
```

### Step 2 — `EventDecoder`

```python
class EventDecoder:
    """Backend-specific bytes → normalised StreamEvent stream.
    Concrete: OllamaDecoder, AnthropicDecoder, OpenAiDecoder."""
    def decode(self, chunk: bytes) -> Iterable[StreamEvent]: ...
```

### Step 3 — `Throttler`

```python
class Throttler:
    """Coalesce token deltas to a flush interval to avoid UI flooding."""
    def __init__(self, every_ms: int): self.every = every_ms / 1000
    def coalesce(self, events: Iterable[StreamEvent]) -> Iterable[StreamEvent]: ...
```

### Step 4 — `StreamingLLM(LLMClient)` (decorator)

```python
class StreamingLLM(LLMClient):
    """Wraps any LLMClient; adds a .stream() method returning StreamEvents.
    For non-streaming inner clients, falls back to one synthetic chunk."""
    def __init__(self, inner: LLMClient, cfg: StreamConfig | None = None):
        self._inner = inner
        self._cfg   = cfg or StreamConfig()
        self._thr   = Throttler(self._cfg.flush_every_ms)
    def complete(self, messages, **kw):                        # blocking API
        return self._inner.complete(messages, **kw)
    def stream(self, messages, **kw) -> Iterable[StreamEvent]: ...
    def cancel(self) -> None: ...                              # cooperative abort
```

### Step 5 — wire it up

```python
# inside CLI.__init__  (per README §Final composition)
base_llm = self._build_llm()                      # default LocalLLMClient
llm = ResilientLLM(TracingLLM(RedactingLLM(
          PromptCache(StreamingLLM(             # ← here, innermost after PromptCache
              base_llm, cfg=self._cfg.streaming)))))
```

### Class-responsibility cheatsheet

| Class           | Owns                                | Swap when                       |
|-----------------|-------------------------------------|---------------------------------|
| `SsePump`       | Read raw chunks from HTTP body      | gRPC streaming                  |
| `EventDecoder`  | Backend-specific JSON → StreamEvent | Add a new model provider        |
| `Throttler`     | UI flush coalescing                 | Per-token rendering needed      |
| `StreamingLLM`  | LLMClient decorator + cancel        | Always-streaming (no decorator) |

### Class diagram

```text
         ┌─────────────────┐
         │  StreamingLLM    │  ── decorator (LLMClient)
         └─┬──────┬───────┘
           │      │ wraps
           ▼      ▼
      ┌────────────┐   inner LLMClient
      │  Throttler   │
      └─┬──────────┘
        │ reads from
        ▼
   ┌──────────────┐   bytes ▶ events
   │ EventDecoder  │ ◀───── SsePump (raw chunks)
   │  (per backend)│
   └──────────────┘

  Legend:  ◇── owns / composes
```

