# 17. Model routing → cheap for summaries, strong for patches

> **Class contract** (see [README → OOP requirements](README.md#oop-requirements))
>
> | File | Class | Notes |
> |---|---|---|
> | `llm/routing.py` | `ModelRouter(LLMClient)` | `__init__(cheap: LLMClient, strong: LLMClient, policy)`; picks per-call |
>
> Sits as the **base** of the LLM decorator stack — every wrapper
> (cache, redact, trace, resilient) wraps the router.

A 50:1 cost ratio between flagship and small models means **routing
saves more money than any other optimization**. The trick is to pick
the right model per task without hurting quality.

> Related: [10. Context budgeting](10-context-budgeting.md), [14. Telemetry & cost](14-telemetry.md), [16. API error handling](16-api-errors.md)

```text
Task type → model
  ├─ summarize history     → cheap (haiku / 4.1-mini)
  ├─ classify intent        → cheap
  ├─ rerank RAG hits        → cheap
  ├─ generate patch         → strong (sonnet / gpt-4.1)
  ├─ debug failing tests    → strong
  ├─ judge eval output      → strongest (opus / o1)
  └─ embed code             → embedding model (text-embedding-3-small)
```

## 17.1 Central config

```python
MODELS = {
    "summarize":  "claude-haiku-4",
    "classify":   "claude-haiku-4",
    "rerank":     "gpt-4.1-mini",
    "patch":      "claude-sonnet-4",
    "debug":      "claude-sonnet-4",
    "judge":      "claude-opus-4",
    "embed":      "text-embedding-3-small",
}

WINDOWS = {
    "claude-haiku-4":   200_000,
    "claude-sonnet-4":  200_000,
    "claude-opus-4":    200_000,
    "gpt-4.1":          1_000_000,
    "gpt-4.1-mini":       128_000,
}
```

## 17.2 Pick model per call

```python
class ModelPicker:
    def __init__(self, models: dict[str, str], windows: dict[str, int],
                 *, spillover_model: str = "gpt-4.1", reserve: int = 8_000):
        self.models, self.windows = models, windows
        self.spillover, self.reserve = spillover_model, reserve

    def pick(self, role: str, est_input_tok: int) -> str:
        model = self.models[role]
        if est_input_tok > self.windows[model] - self.reserve:
            return self.spillover
        return model
```

## 17.3 Two-tier patch flow

Use the cheap model to *plan* (which files? which functions?), then
the strong model to *write the diff*. Cuts cost ~3× on long tasks.

```python
class TwoTierEditor:
    def __init__(self, client, models: dict[str, str], symbol_lookup):
        self.client, self.models, self._lookup = client, models, symbol_lookup

    def edit(self, task: str, repo_path: str):
        plan = self.client.messages.create(
            model=self.models["classify"],
            messages=[{"role": "user",
                       "content": f"Which files & functions to edit for: {task}\n"
                                  f"Reply as JSON: [{{file, symbol, why}}]"}],
            max_tokens=500,
        )
        targets = json.loads(plan.content[0].text)

        # Pull only those targets into the strong model's context
        code = "\n\n".join(self._lookup(t["file"], t["symbol"])["source"]
                           for t in targets)
        return self.client.messages.create(
            model=self.models["patch"],
            messages=[{"role": "user",
                       "content": f"Task: {task}\n\nCode:\n{code}\n\nEmit a unified diff."}],
            max_tokens=4000,
        )
```

## 17.4 Pitfalls

```text
- Cheap model used for patch       → silently breaks tests; route by role, not vibes
- Hardcoding model strings         → use the MODELS dict, swap in one place
- Window mismatch                   → see 17.2; falling off the end is a 400
- Pricing changes                   → re-pull from provider docs monthly (see 14)
- Different tokenizers per provider → count with the right one (see 10.1)
```

## Coding steps (class-based reference implementation)

**Default = free / offline:** `ModelRouter(cheap=LocalLLMClient,
strong=LocalLLMClient, policy=…)` — both slots are the same free local
model by default, so the router is a no-op for a zero-spend setup.
When `ANTHROPIC_API_KEY` is present the `_build_llm()` factory
([README §Final composition](README.md#final-composition-the-wiring))
automatically promotes `strong` to `AnthropicClient`; OpenAI is the
opt-in alternative. Paid swap is therefore **transparent** — no code
change in the routing layer itself.

Routing is **five cooperating classes** behind a single
`ModelRouter(LLMClient).complete(messages)` decorator.

### Step 0 — dataclasses

```python
@dataclass
class RoutingPolicy:
    cheap_max_tokens:    int   = 2_000     # if estimated > this → strong
    strong_keywords:     list[str] = field(default_factory=lambda: [
        "plan", "refactor", "design", "architect"])
    multi_file_threshold: int  = 3         # > N files touched → strong
    cost_ceiling_usd:    float = 0.10      # one call ceiling
    explain:             bool  = True      # log the reason per call

@dataclass
class RoutingDecision:
    backend: str                # "cheap" | "strong"
    reason:  str
```

### Step 1 — `Classifier`

```python
class Classifier:
    """Decide cheap-vs-strong from cheap signals only (no extra LLM call).
    Looks at message length, keywords, attached file count, tool history."""
    def __init__(self, policy: RoutingPolicy): self.policy = policy
    def decide(self, messages: list[dict], context: dict) -> RoutingDecision: ...
```

### Step 2 — `CostMeter`

```python
class CostMeter:
    """Estimate $ for a call from token count + provider price-list.
    Free local calls are recorded as 0 — still useful for budget reports."""
    def __init__(self, prices: dict[str, dict]): ...
    def estimate(self, model: str, in_tokens: int, out_tokens: int) -> float: ...
```

### Step 3 — `BudgetGuard`

```python
class BudgetGuard:
    """Per-session and per-day spend caps. Forces cheap when exceeded."""
    def __init__(self, daily_usd: float, session_usd: float): ...
    def allow_strong(self) -> bool: ...
    def note_spend(self, usd: float) -> None: ...
```

### Step 4 — `RoutingTelemetry`

```python
class RoutingTelemetry:
    """Record per-call (decision, reason, model, cost) for evals + dashboards."""
    def __init__(self, telemetry: TelemetryLogger): self.tel = telemetry
    def record(self, dec: RoutingDecision, model: str, cost: float) -> None: ...
```

### Step 5 — `ModelRouter(LLMClient)` (orchestrator)

```python
class ModelRouter(LLMClient):
    """Picks `cheap` or `strong` per call. Both are LLMClients themselves
    so the rest of the agent is oblivious."""
    def __init__(self, *, cheap: LLMClient, strong: LLMClient,
                 policy: RoutingPolicy, budget: BudgetGuard | None = None,
                 telemetry: RoutingTelemetry | None = None):
        self.cheap, self.strong = cheap, strong
        self.cls   = Classifier(policy)
        self.bud   = budget or BudgetGuard(1.0, 0.25)
        self.tel   = telemetry
    def complete(self, messages, **kw):
        dec = self.cls.decide(messages, kw.get("context", {}))
        if dec.backend == "strong" and not self.bud.allow_strong():
            dec = RoutingDecision("cheap", "budget cap reached")
        client = self.strong if dec.backend == "strong" else self.cheap
        out = client.complete(messages, **kw)
        if self.tel: self.tel.record(dec, getattr(client, "model", "?"), 0.0)
        return out
```

### Step 6 — wire it up

```python
# Already drives _build_llm() in CLI.__init__  (README §Final composition)
def _build_llm(self) -> LLMClient:
    backend = self._cfg.llm.backend
    if backend == "openai":    return OpenAIClient(self._cfg.llm)
    if backend == "anthropic": return AnthropicClient(self._cfg.llm)
    if backend == "local":     return LocalLLMClient(self._cfg.llm)
    # "auto" (default): prefer free local; promote to ModelRouter only if a key is set.
    if os.environ.get("ANTHROPIC_API_KEY"):
        return ModelRouter(
            cheap   = LocalLLMClient(self._cfg.llm),
            strong  = AnthropicClient(self._cfg.llm.with_model(self._cfg.llm.strong_model)),
            policy  = self._cfg.llm.routing,
            budget  = BudgetGuard(self._cfg.llm.daily_usd, self._cfg.llm.session_usd),
            telemetry = RoutingTelemetry(self.telemetry),
        )
    if os.environ.get("OPENAI_API_KEY"):
        return ModelRouter(cheap=LocalLLMClient(...),
                           strong=OpenAIClient(...), policy=...)
    return LocalLLMClient(self._cfg.llm)             # default — free, offline, zero spend
```

### Class-responsibility cheatsheet

| Class              | Owns                                | Swap when                       |
|--------------------|-------------------------------------|---------------------------------|
| `RoutingPolicy`    | Per-call decision tunables          | Per-tenant policies             |
| `Classifier`       | Cheap/strong heuristic              | Learned router (small LLM)      |
| `CostMeter`        | $ estimation per provider           | Add a provider                  |
| `BudgetGuard`      | Spend caps + force-cheap on exceed  | Per-team budgets                |
| `RoutingTelemetry` | Log decisions for evals             | Stream to dashboards            |
| `ModelRouter`      | LLMClient decorator                 | Always-on (skip the decorator)  |

### Class diagram

```text
           ┌─────────────────┐
           │  ModelRouter    │  ── LLMClient (decorator)
           └─┬─────┬──────┬──┘
             │     │      │ picks one per call
             ▼     ▼      ▼
      ┌──────── ┐ ┌──────────┐ ┌──────────┐
      │cheap    │ │ strong   │ │Classifier│
      │LLMClient│ │LLMClient │ │ (policy) │
      │(default │ │(default  │ └──────────┘
      │= local) │ │= local;  │
      └──────── ┘ │ paid if  │ ┌───────────┐
                  │ key set) │ │BudgetGuard│ ══▶ force-cheap on cap
                  └──────────┘ └───────────┘

                              ┌─────────────────┐
                              │ RoutingTelemetry│ ══▶ §14 spans
                              └─────────────────┘

  Legend:  ◇── owns      ══▶ emits / coordinates
```

