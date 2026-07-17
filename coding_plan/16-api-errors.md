# 16. API error handling → backoff on 429 / 5xx / context overflow

> **Class contract** (see [README → OOP requirements](README.md#oop-requirements))
>
> | File | Class | Notes |
> |---|---|---|
> | `llm/resilient.py` | `ResilientLLM(LLMClient)` | **decorator**: retry/backoff on 429/5xx, context-overflow handling |
>
> Sits as the **outermost** wrapper in the LLM decorator stack so every
> call (including those from `TracingLLM`, `RedactingLLM`, etc.) is retried.

LLM APIs fail. Naïve retry loops either give up too early or hammer
the provider into a longer ban. Use exponential backoff with jitter,
classify errors, and treat context-overflow as a *recoverable* event
by triggering compaction.

> Related: [10. Context budgeting](10-context-budgeting.md), [13. Streaming output](13-streaming.md), [14. Telemetry & cost](14-telemetry.md)

```text
Call LLM
  ├─ 200 OK              → return
  ├─ 429 / 529 (rate)    → sleep(backoff + jitter), retry
  ├─ 500 / 502 / 503     → retry up to N
  ├─ 400 context_length  → compact_history(), rebuild messages, retry
  ├─ 401 / 403 (auth)    → fail fast, don't retry
  └─ network timeout     → retry with longer timeout
```

## 16.1 Classify errors

```python
import time, random

class APIError(Exception): ...
class RateLimited(APIError): ...
class Transient(APIError): ...
class ContextOverflow(APIError): ...
class Fatal(APIError): ...


class ErrorClassifier:
    @staticmethod
    def classify(exc) -> type[APIError]:
        status = getattr(exc, "status_code", None)
        msg = str(exc).lower()
        if status in (429, 529):                 return RateLimited
        if status in (500, 502, 503, 504):       return Transient
        if status == 400 and "context" in msg:   return ContextOverflow
        if status in (401, 403, 404):            return Fatal
        if "timeout" in msg or "connection" in msg: return Transient
        return Fatal
```

## 16.2 Backoff with jitter

```python
class Backoff:
    def __init__(self, base: float = 1.0, cap: float = 60.0):
        self.base, self.cap = base, cap

    def delay(self, attempt: int) -> float:
        # exponential + full jitter (AWS recipe)
        return random.uniform(0, min(self.cap, self.base * 2 ** attempt))

    def sleep_for(self, exc, attempt: int) -> float:
        """Honor `Retry-After` header if present, else exponential backoff."""
        ra = getattr(exc, "response", None) and exc.response.headers.get("Retry-After")
        if ra and ra.isdigit():
            return int(ra)
        return self.delay(attempt)
```

## 16.3 Resilient call wrapper

```python
class ResilientLLMClient:
    def __init__(self, client, compactor, *,
                 max_attempts: int = 5,
                 backoff: Backoff | None = None,
                 classifier: type[ErrorClassifier] = ErrorClassifier):
        self._client     = client
        self._compactor  = compactor          # HistoryCompactor (see 10.4)
        self.max_attempts = max_attempts
        self._backoff    = backoff or Backoff()
        self._classifier = classifier

    def call(self, messages: list[dict], **kwargs):
        for attempt in range(self.max_attempts):
            try:
                return self._client.messages.create(messages=messages, **kwargs)
            except Exception as exc:
                kind = self._classifier.classify(exc)
                if kind is Fatal:
                    raise
                if kind is ContextOverflow:
                    messages = self._compactor.compact(messages)
                    continue
                if attempt == self.max_attempts - 1:
                    raise
                sleep_s = self._backoff.sleep_for(exc, attempt)
                log.warning("LLM %s; retry in %.1fs (attempt %d)",
                            kind.__name__, sleep_s, attempt + 1)
                time.sleep(sleep_s)
```

## 16.4 Honor `Retry-After`

The `Retry-After` header (when the server provides one) is consulted by
`Backoff.sleep_for(exc, attempt)` shown above — no separate function is
needed.

## 16.5 Pitfalls

```text
- Retrying 401                       → wastes quota; fail fast
- No jitter                          → herds of clients retry in lockstep
- Retrying non-idempotent tool calls → only retry the LLM call, not the tool
                                       (apply_patch on attempt 2 may double-apply)
- Silent retries                     → always log; otherwise cost telemetry
                                       (14) under-reports
- Eating ContextOverflow w/o compaction → infinite loop
```

## Coding steps (class-based reference implementation)

**Default = free / offline:** pure-Python tenacity-style retry +
exponential backoff + circuit breaker + jittered scheduling — no
external service. `ResilientLLM(LLMClient)` is a decorator over **any**
`LLMClient` (including the free `LocalLLMClient`). Paid = none — all
local logic.

Resilience is **five cooperating classes** behind a single
`ResilientLLM(inner)` decorator. Sits at the **outermost** position in
the LLM decorator stack ([README §Final composition](README.md#final-composition-the-wiring))
so every other layer (cache / redact / trace / stream) is retried as one unit.

### Step 0 — dataclasses

```python
@dataclass
class RetryConfig:
    max_attempts:    int   = 5
    initial_delay_s: float = 0.5
    max_delay_s:     float = 30.0
    multiplier:      float = 2.0
    jitter:          bool  = True
    retry_on:        list[str] = field(default_factory=lambda: [
        "RateLimit", "Overloaded", "Network", "Timeout", "5xx"])
    circuit_break_after: int = 8     # consecutive failures → open the circuit
    circuit_reset_s:     int = 60

@dataclass
class FailureKind:
    name:        str
    retryable:   bool
    user_facing: str
```

### Step 1 — `FailureClassifier`

```python
class FailureClassifier:
    """Map provider exceptions → FailureKind taxonomy.
    Knows about Anthropic / OpenAI / Ollama / generic HTTP errors."""
    def classify(self, exc: BaseException) -> FailureKind: ...
```

### Step 2 — `BackoffPolicy`

```python
class BackoffPolicy:
    """Exponential backoff with jitter, capped at max_delay_s."""
    def __init__(self, cfg: RetryConfig): self.cfg = cfg
    def delay_for(self, attempt: int) -> float: ...
```

### Step 3 — `CircuitBreaker`

```python
class CircuitBreaker:
    """Three-state breaker: closed → open → half-open. Per-provider."""
    def __init__(self, cfg: RetryConfig): ...
    def record_success(self) -> None: ...
    def record_failure(self) -> None: ...
    def allow(self) -> bool: ...
```

### Step 4 — `RetryRunner`

```python
class RetryRunner:
    """Generic retry harness; reused by `ResilientLLM` and any other client
    (e.g. resilient embedder calls in §2.4)."""
    def __init__(self, cfg: RetryConfig, *, classifier: FailureClassifier,
                 backoff: BackoffPolicy, breaker: CircuitBreaker,
                 telemetry: TelemetryLogger | None = None):
        ...
    def call(self, fn: Callable[[], T], *, op_name: str = "") -> T: ...
```

### Step 5 — `ResilientLLM(LLMClient)` (decorator)

```python
class ResilientLLM(LLMClient):
    """Outermost decorator; retries every wrapped layer as one operation."""
    def __init__(self, inner: LLMClient, cfg: RetryConfig | None = None,
                 telemetry: TelemetryLogger | None = None):
        cfg = cfg or RetryConfig()
        self._inner = inner
        self._runner = RetryRunner(
            cfg,
            classifier = FailureClassifier(),
            backoff    = BackoffPolicy(cfg),
            breaker    = CircuitBreaker(cfg),
            telemetry  = telemetry,
        )
    def complete(self, messages, **kw):
        return self._runner.call(lambda: self._inner.complete(messages, **kw),
                                 op_name="llm.complete")
```

### Step 6 — wire it up

```python
# inside CLI.__init__  (per README §Final composition)
base_llm = self._build_llm()                       # default LocalLLMClient
llm = ResilientLLM(                                # ← outermost
          TracingLLM(
            RedactingLLM(
              PromptCache(StreamingLLM(base_llm)),
              self.redactor),
            self.telemetry),
          cfg       = self._cfg.retry,
          telemetry = self.telemetry)
```

### Class-responsibility cheatsheet

| Class               | Owns                                | Swap when                       |
|---------------------|-------------------------------------|---------------------------------|
| `RetryConfig`       | Attempts / delays / retry-on        | Per-tenant SLAs                 |
| `FailureClassifier` | exception → FailureKind             | Add a provider                  |
| `BackoffPolicy`     | Delay schedule + jitter             | Decorrelated jitter             |
| `CircuitBreaker`    | open/half-open/closed state         | Per-endpoint isolation          |
| `RetryRunner`       | Generic retry harness               | Reuse for embedder / rerank API |
| `ResilientLLM`      | Outermost LLM decorator             | Always-on (skip the decorator)  |

### Class diagram

```text
            ┌──────────────────┐
            │  ResilientLLM     │  ── outermost decorator
            └─┬────────────────┘
              │ wraps / retries
              ▼
         ┌───────────────┐    inner LLMClient stack
         │   RetryRunner    │
         └─┬───┬─────┬────┘
           │   │     │
           ▼   ▼     ▼
  ┌────────────┐ ┌──────────┐ ┌─────────────┐
  │ Failure     │ │ Backoff  │ │ CircuitBreaker│
  │ Classifier  │ │ Policy   │ │  (open/closed)│
  └────────────┘ └──────────┘ └─────────────┘

  Legend:  ◇── owns / composes
```

