# 14. Telemetry & cost → know what you're spending

> **Class contract** (see [README → OOP requirements](README.md#oop-requirements))
>
> | File | Class | Notes |
> |---|---|---|
> | `telemetry/logger.py` | `TelemetryLogger` | structured JSONL writer |
> | `telemetry/cost.py` | `CostCalculator` | tokens × price table |
> | `telemetry/tracer.py` | `TracingLLM(LLMClient)` | **decorator** that times every call and writes to `TelemetryLogger` |
>
> Composition: `TracingLLM(RedactingLLM(...), TelemetryLogger(...), CostCalculator(...))`.

You can't optimize what you don't measure. Log every LLM call and every
tool call to a local SQLite file (or JSONL). Compute cost from token
usage and a per-model price table.

> Related: [9. Tool / function calling](09-tool-calling.md), [10. Context budgeting](10-context-budgeting.md), [17. Model routing](17-model-routing.md)

```text
LLM call → record { model, input_tok, output_tok, latency_ms, cost_usd }
Tool call → record { name, args_hash, result_size, latency_ms, error }
  ↓
Append-only log (SQLite / JSONL)
  ↓
CLI report: total spend, slowest tools, redaction hits
```

## 14.1 Price table

```python
class CostTable:
    """USD per 1M tokens, input / output. Update when providers change pricing."""

    PRICES = {
        "claude-sonnet-4":  (3.00, 15.00),
        "claude-haiku-4":   (0.25,  1.25),
        "gpt-4.1":          (2.50, 10.00),
        "gpt-4.1-mini":     (0.15,  0.60),
    }

    @classmethod
    def cost_usd(cls, model: str, input_tok: int, output_tok: int) -> float:
        pin, pout = cls.PRICES.get(model, (0, 0))
        return (input_tok * pin + output_tok * pout) / 1_000_000
```

## 14.2 Append-only log

```python
import sqlite3, time, json
from pathlib import Path

class TelemetryLogger:                              # SQLite-backed sketch; see Coding steps for the JSONL-backed canonical version
    def __init__(self, path: str = ".agent/telemetry.db"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS llm_calls (
                ts REAL, model TEXT, input_tok INT, output_tok INT,
                latency_ms INT, cost_usd REAL, stop_reason TEXT
            )""")
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS tool_calls (
                ts REAL, name TEXT, args TEXT, result_bytes INT,
                latency_ms INT, error TEXT
            )""")

    def log_llm(self, model, input_tok, output_tok, latency_ms, stop_reason):
        self.db.execute(
            "INSERT INTO llm_calls VALUES (?,?,?,?,?,?,?)",
            (time.time(), model, input_tok, output_tok, latency_ms,
             CostTable.cost_usd(model, input_tok, output_tok), stop_reason),
        )
        self.db.commit()

    def log_tool(self, name, args, result, latency_ms, error=None):
        self.db.execute(
            "INSERT INTO tool_calls VALUES (?,?,?,?,?,?)",
            (time.time(), name, json.dumps(args)[:1000],
             len(json.dumps(result)), latency_ms, error),
        )
        self.db.commit()
```

## 14.3 Wrap the LLM client

```python
class TelemetryLLMClient:
    def __init__(self, client, telemetry: TelemetryLogger):
        self._client, self._tel = client, telemetry

    def send(self, messages: list[dict], **kwargs):
        t0 = time.time()
        resp = self._client.messages.create(messages=messages, **kwargs)
        self._tel.log_llm(
            model=kwargs["model"],
            input_tok=resp.usage.input_tokens,
            output_tok=resp.usage.output_tokens,
            latency_ms=int((time.time() - t0) * 1000),
            stop_reason=resp.stop_reason,
        )
        return resp
```

## 14.4 Daily report

```sql
SELECT model,
       SUM(input_tok)  AS in_tok,
       SUM(output_tok) AS out_tok,
       ROUND(SUM(cost_usd), 2) AS spend_usd,
       COUNT(*) AS calls
FROM llm_calls
WHERE ts > strftime('%s', 'now', '-1 day')
GROUP BY model;
```

## 14.5 Pitfalls

```text
- Logging full prompts → DB explodes; log token counts + a hash, not text
- Forgetting cached-token discounts → underestimates rebates from prompt caching
- Per-call cost only → also alert on per-task cost (full agent_loop run)
- DB lock contention → use WAL mode for concurrent writers
```

## Coding steps (class-based reference implementation)

**Default = free / offline:** JSONL on disk
(`.agent/telemetry.jsonl`) + OpenTelemetry SDK exporting to a local
file or stdout (no collector needed). Paid swap = Honeycomb / Datadog /
Langfuse via the same `OtelExporter` ABC — set
`OTEL_EXPORTER_OTLP_ENDPOINT` and you're done.

Telemetry is **five cooperating classes** behind a single
`TelemetryLogger.span(name)` context-manager entry point. Wrapped
around the LLM as `TracingLLM` ([README §Final composition](README.md#final-composition-the-wiring)).

### Step 0 — dataclasses

```python
@dataclass
class TelemetryConfig:
    backend:    str = "jsonl"        # "jsonl" (default) | "otel" | "honeycomb"
    path:       str = ".agent/telemetry.jsonl"
    otel_endpoint: str | None = None
    sample_rate:   float = 1.0

@dataclass
class SpanRecord:
    name:       str
    start_ns:   int
    end_ns:     int
    attrs:      dict
    parent_id:  str | None = None
    trace_id:   str = ""
    span_id:    str = ""
    error:      str | None = None
```

### Step 1 — `Clock`

```python
class Clock:
    """Wraps time.time_ns; injectable for deterministic tests."""
    def now_ns(self) -> int: return time.time_ns()
```

### Step 2 — `SpanCollector` ABC + concretes

```python
class SpanCollector(ABC):
    @abstractmethod
    def emit(self, span: SpanRecord) -> None: ...

class JsonlCollector(SpanCollector):
    """Default — free, append-only JSONL."""
    def __init__(self, path: str): ...

class OtelCollector(SpanCollector):
    """OTel SDK → OTLP endpoint (free if pointed at a local file/console)."""
    def __init__(self, endpoint: str | None = None): ...
```

### Step 3 — `Sampler`

```python
class Sampler:
    """Drop a configurable fraction of spans (head sampling)."""
    def __init__(self, rate: float): self.rate = rate
    def keep(self, name: str) -> bool: ...
```

### Step 4 — `TelemetryLogger` (orchestrator)

```python
class TelemetryLogger:
    """Public API: `with logger.span("rag.search", lang="py") as s: …`."""
    def __init__(self, cfg: TelemetryConfig):
        self._sampler   = Sampler(cfg.sample_rate)
        self._clock     = Clock()
        self._collector = (OtelCollector(cfg.otel_endpoint)
                           if cfg.backend == "otel" else JsonlCollector(cfg.path))
    @contextmanager
    def span(self, name: str, **attrs): ...
    def event(self, name: str, **attrs) -> None: ...
    def metric(self, name: str, value: float, **labels) -> None: ...
```

### Step 5 — `TracingLLM(LLMClient)` (decorator)

```python
class TracingLLM(LLMClient):
    """Wrap any LLMClient; record per-call duration / token counts / errors."""
    def __init__(self, inner: LLMClient, telemetry: TelemetryLogger):
        self._inner, self._tel = inner, telemetry
    def complete(self, messages, **kw):
        with self._tel.span("llm.complete", model=getattr(self._inner, "model", "?")):
            return self._inner.complete(messages, **kw)
```

### Step 6 — wire it up

```python
# inside CLI.__init__  (per README §Final composition)
self.telemetry = TelemetryLogger(self._cfg.telemetry)
base_llm = self._build_llm()
llm = ResilientLLM(TracingLLM(                  # ← here
          RedactingLLM(
            PromptCache(StreamingLLM(base_llm)),
            self.redactor),
          self.telemetry))
```

### Class-responsibility cheatsheet

| Class             | Owns                                | Swap when                       |
|-------------------|-------------------------------------|---------------------------------|
| `Clock`           | Time source                         | Deterministic tests             |
| `SpanCollector`   | Where spans go                      | Add a backend                   |
| `JsonlCollector`  | Free disk-only collector            | — default                       |
| `OtelCollector`   | OTel SDK → any OTLP endpoint        | Honeycomb / Datadog / Langfuse  |
| `Sampler`         | Head sampling                       | Tail sampling needed            |
| `TelemetryLogger` | Public span/event/metric API        | Multi-tenant trace separation   |
| `TracingLLM`      | LLMClient decorator                 | Always-on (no decorator)        |

### Class diagram

```text
           ┌───────────────────┐
           │  TelemetryLogger   │  ── with logger.span(…)
           └─┬───┬─────┬──────┘
             │   │     │
             ▼   ▼     ▼
        ┌──────┐ ┌────────┐ ┌──────────────┐
        │Clock │ │Sampler │ │ SpanCollector │
        └──────┘ └────────┘ └─┬────────┬────┘
                              │        │
                              ▼        ▼
                       ┌──────────┐  ┌──────────┐
                       │ Jsonl    │  │  Otel    │
                       │ (default)│  │ (opt-in) │
                       └──────────┘  └──────────┘

  TracingLLM(LLMClient) decorator wraps every LLM call in a span.
  Legend:  ◇── owns
```

