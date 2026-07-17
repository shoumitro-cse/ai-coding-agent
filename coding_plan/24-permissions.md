# 24. Permissions & .agentignore → fine-grained approval

> **Class contract** (see [README → OOP requirements](README.md#oop-requirements))
>
> | File | Class | Notes |
> |---|---|---|
> | `safety/permissions.py` | `PermissionPolicy` | per-tool allow/ask/deny |
> | `safety/ignore.py` | `IgnoreMatcher` | gitignore-syntax allow/deny per tool |
>
> Both are constructor-injected into `SafetyGate` ([08](08-safety-limits.md)).

[Section 8](08-safety-limits.md) blocks a hardcoded denylist of
commands. That's necessary but coarse. Real users want:

- "`apply_patch` is fine, but always ask before touching `.github/`"
- "`run_command` is auto-approved for `pytest`, ask for everything else"
- "Never let the agent even *read* `secrets/`"
- "Auto-mode: skip all confirmations for the next 10 minutes"

This is the per-tool approval + file-visibility layer.

> Related: [8. Safety limits](08-safety-limits.md), [9. Tool / function calling](09-tool-calling.md), [12. Secret redaction](12-secret-redaction.md), [23. Configuration](23-config.md)

## 24.1 `.agentignore` — file visibility

Same syntax as `.gitignore`. Files matching it are invisible to
[indexing](01-code-indexing.md), [RAG](02-rag-search.md), and
`read_file`. This is stricter than redaction — the file's *existence*
is hidden.

```text
# .agentignore
secrets/
infra/terraform/state/
*.pem
*.key
fixtures/large_corpus/**
```

```python
import pathspec


class AgentIgnore:
    def __init__(self, repo_path: str):
        self.repo_path = repo_path
        f = Path(repo_path) / ".agentignore"
        lines = f.read_text().splitlines() if f.exists() else []
        self._spec = pathspec.PathSpec.from_lines("gitwildmatch", lines)

    def is_visible(self, path: str) -> bool:
        rel = str(Path(path).relative_to(self.repo_path))
        return not self._spec.match_file(rel)
```

Wire into the indexer's `should_index` (1.1) AND the dispatcher's `read_file` (9.3).

## 24.2 Per-tool approval policy

```python
# in .agent/config.toml
[permissions]
read_file        = "auto"          # always allowed
rag_search       = "auto"
get_diff         = "auto"
apply_patch      = "ask"           # confirm each call
run_command      = "rules"         # check rules below
"mcp.*"          = "ask"

[[permissions.run_command_rules]]
match  = ["pytest", "ruff", "mypy", "black", "isort", "go", "cargo"]
action = "auto"

[[permissions.run_command_rules]]
match  = ["git", "push"]            # `git push ...`
action = "deny"

[[permissions.run_command_rules]]
default = true
action  = "ask"

[[permissions.apply_patch_rules]]
path_glob = ".github/**"
action    = "deny"

[[permissions.apply_patch_rules]]
path_glob = "infra/**"
action    = "ask"

[[permissions.apply_patch_rules]]
default = true
action  = "auto"           # everything else patches freely
```

## 24.3 Decision engine

```python
class PermissionDecider:
    def __init__(self, cfg):
        self.cfg = cfg

    def decide(self, tool: str, args: dict) -> str:
        """Return 'auto' | 'ask' | 'deny'."""
        cfg = self.cfg
        policy = cfg.permissions.get(tool) or _wildcard_match(cfg.permissions, tool)
        if policy in ("auto", "ask", "deny"):
            return policy
        if policy == "rules":
            rules = cfg.permissions[f"{tool}_rules"]
            for r in rules:
                if r.get("default"):
                    return r["action"]
                if tool == "run_command" and any(p in args["cmd"] for p in r["match"]):
                    return r["action"]
                if tool == "apply_patch" and _patch_touches(args["patch"], r["path_glob"]):
                    return r["action"]
        return "ask"        # safe default
```

## 24.4 Auto-mode toggle (with TTL)

For productive sessions, let the user grant blanket auto-approval —
but only for a bounded time, so a runaway agent can't silently
destroy things overnight.

```python
class AutoMode:
    def __init__(self):
        self.until = 0
    def enable(self, minutes: int = 10):
        self.until = time.time() + minutes * 60
    def active(self) -> bool:
        return time.time() < self.until


class GatedDispatcher:
    def __init__(self, dispatch, decider: PermissionDecider,
                 auto_mode: AutoMode, *, prompt=confirm):
        self._dispatch = dispatch
        self._decider  = decider
        self._auto     = auto_mode
        self._prompt   = prompt

    def call(self, name: str, args: dict):
        decision = self._decider.decide(name, args)
        if decision == "deny":
            return {"error": f"tool {name} denied by policy"}
        if decision == "ask" and not self._auto.active():
            if not self._prompt(f"Run {name}({args})?"):
                return {"error": "user rejected"}
        return self._dispatch[name](**args)
```

CLI: `agent --auto 10` enables auto-mode for 10 minutes.

## 24.5 Audit log

Every decision (auto / ask / deny / user-yes / user-no) is appended
to [telemetry](14-telemetry.md). Required for any team / compliance
use case.

```python
telemetry.log_tool(
    name=name,
    args=args,
    result=result,
    latency_ms=latency,
    error=None,
)
# extend the schema with: decision TEXT, user_response TEXT
```

## 24.6 Pitfalls

```text
- Wildcard policies too broad        → "mcp.*=auto" is a footgun; default
                                        to "ask" for any new MCP tool
- .agentignore vs .gitignore         → these are independent on purpose;
                                        an indexed file may not be in git,
                                        and an ignored file may be in git
- Bypassing visibility via shell     → `cat secrets/x` works even if the
                                        file is in .agentignore; the run_command
                                        rules must also block it
- TTL auto-mode forgotten on crash   → re-prompt on every CLI start; never
                                        persist auto-mode across processes
- Decision drift from prompt         → put the policy in the SYSTEM prompt
                                        too (see 21) so the model self-restricts
                                        BEFORE the gate kicks in
```

## Coding steps (class-based reference implementation)

**Default = free / offline:** pure-Python rule engine reading TOML +
`pathspec` for `.agentignore` matching (one tiny dep). Paid swap = OPA
/ Cedar policy engines via the same `PolicyBackend` ABC.

Permissions are **three cooperating classes** behind a single
`PermissionPolicy.decide(tool, args)` entry point. The gate sits in
front of every `Tool.run()` call (§9).

### Step 0 — dataclasses

```python
@dataclass
class PermissionRule:
    tool:      str            # glob: "apply_*", "run_command", "*"
    file_glob: str   = ""     # "" = all files
    decision:  str   = "ask"  # "allow" | "ask" | "deny"
    ttl_sec:   int   = 0      # >0 enables auto-mode for that window

@dataclass
class PermissionDecision:
    allow:  bool
    reason: str
```

### Step 1 — `AgentignoreMatcher`

```python
class AgentignoreMatcher:
    """Apply `.agentignore` glob spec to file paths."""
    def __init__(self, repo: str):
        lines = (Path(repo) / ".agentignore").read_text().splitlines() \
                if (Path(repo) / ".agentignore").exists() else []
        self.spec = pathspec.PathSpec.from_lines("gitwildmatch", lines)
    def is_visible(self, file: str) -> bool:
        return not self.spec.match_file(file)
```

### Step 2 — `RuleMatcher`

```python
class RuleMatcher:
    """Match (tool, file) against ordered allow/ask/deny rules."""
    def __init__(self, rules: list[PermissionRule]):
        self.rules, self.auto_until = rules, 0.0
    def match(self, tool: str, file: str = "") -> PermissionDecision: ...
    def grant_auto(self, ttl_sec: int) -> None:
        self.auto_until = time.time() + ttl_sec
```

### Step 3 — `PermissionPolicy` (orchestrator)

```python
class PermissionPolicy:
    """Front gate for every Tool.run(); returns True iff allowed."""
    def __init__(self, rules: list[PermissionRule], repo: str = "."):
        self._rules   = RuleMatcher(rules)
        self._ignorer = AgentignoreMatcher(repo)
    def decide(self, tool: str, file_arg: str = "",
               user_confirmed: bool = False) -> bool: ...
```

### Step 4 — wire it up

```python
# inside CLI.__init__  (per README §Final composition)
self.permissions = PermissionPolicy(
    rules = [PermissionRule(**r) for r in self._cfg.permissions.rules],
    repo  = self._cfg.repo_root,
)
self.safety      = SafetyGate(self.permissions, self._cfg.safety)   # §8
```

### Class-responsibility cheatsheet

| Class                | Owns                                | Swap when                  |
|----------------------|-------------------------------------|----------------------------|
| `PermissionRule`     | One rule wire format                | Schema versioning          |
| `AgentignoreMatcher` | `.agentignore` enforcement          | `.gitignore`-style files   |
| `RuleMatcher`        | Glob match + auto-mode TTL          | Add precedence overlays    |
| `PermissionPolicy`   | Composition + decide(tool, args)    | OPA / Cedar policy backend |

### Class diagram

```text
          ┌───────────────────┐
          │  PermissionPolicy   │  ── decide(tool, args) → bool
          └─┬───────┬────────┘
            │         │
            ▼         ▼
   ┌────────────┐  ┌───────────────────┐
   │ RuleMatcher  │  │ AgentignoreMatcher│
   │ (allow/ask/  │  │ (.agentignore)    │
   │  deny + TTL) │  └───────────────────┘
   └────────────┘

  Legend:  ◇── owns / composes
```

