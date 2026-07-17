# 23. Configuration → one source of truth

> **Class contract** (see [README → OOP requirements](README.md#oop-requirements))
>
> | File | Class | Notes |
> |---|---|---|
> | `config/schema.py` | `AgentConfig` | pydantic `BaseModel` |
> | `config/load.py` | `ConfigLoader` | merges `defaults.toml` + `.agent/config.toml` + env; `.load() -> AgentConfig` |
> | `config/defaults.toml` | (data) | ships in package; **`[embedding] backend = "local"`** is the default (free `LocalEmbedder`) |
>
> `CLI.__init__` calls `ConfigLoader().load()` first, then passes
> config slices to every other constructor. **No** module-level
> globals — every constant lives in `AgentConfig`.

Constants are scattered across the plan: `IGNORE_DIRS` (1.1),
`MODEL_WINDOW` (10.3), `DENY_COMMANDS` (8.3), `MODELS` (17.1),
`PRICES` (14.1), `SECRET_PATTERNS` (12.2), `LSP_SERVERS` (19.1),
`NETWORK_ALLOWED_TOOLS` (11.3), price tables, timeouts, image names…

In production this becomes unmaintainable. Centralize into one
`.agent/config.toml` per repo, plus a global `~/.config/agent/config.toml`
for user defaults.

> Related: every other section (it consolidates their constants)

```text
~/.config/agent/config.toml      ← user defaults  (api keys, default model)
   ↓ overridden by
.agent/config.toml                ← per-repo      (test_cmd, ignore paths)
   ↓ overridden by
CLI flags / env vars              ← per-invocation
```

## 23.1 Schema

```toml
# .agent/config.toml

[repo]
name = "my-app"
language = "python"
framework = "fastapi"
test_cmd = ["pytest", "-q"]
lint_cmd = ["ruff", "check", "."]

[index]
ignore_dirs = [".git", ".venv", "node_modules", "dist", "build"]
ignore_globs = ["**/*.min.js", "**/vendor/**"]
embedding_model = "text-embedding-3-small"
chunk_size = 800
chunk_overlap = 100

[models]
classify  = "claude-haiku-4"
patch     = "claude-sonnet-4"
judge     = "claude-opus-4"
embed     = "text-embedding-3-small"

[budget]
model_window   = 200_000
reply_reserve  = 4_000
system_reserve = 2_000
tools_reserve  = 1_500
max_steps      = 20
max_retries    = 3
max_cost_usd_per_task = 1.00

[sandbox]
image = "python:3.12-slim"
memory = "1g"
cpus = 2
pids_limit = 256
network = "none"
network_allowed_tools = ["pip", "npm", "uv"]
timeout_s = 60

[safety]
deny_commands = ["rm", "mkfs", "dd", "shutdown"]
deny_patterns = ["rm -rf", "git push --force", "git reset --hard"]
protected_branches = ["main", "master", "release/*"]
protected_paths = [".github/**", ".gitlab-ci.yml", "infra/**"]

[secrets]
file_names = [".env", "id_rsa", ".npmrc", "credentials.json"]
dir_names  = [".aws", ".ssh", ".gnupg", ".kube"]
extra_patterns = []           # repo-specific token formats

[telemetry]
db_path = ".agent/telemetry.db"
log_prompts = false           # log token counts only

[lsp]
"python" = ["pyright-langserver", "--stdio"]
"typescript" = ["typescript-language-server", "--stdio"]
"go" = ["gopls"]

[prompt]
version = "v2"
path = "prompts/system.v2.md"
```

## 23.2 Loader with precedence

```python
import tomllib
from pathlib import Path

DEFAULTS = tomllib.loads(BUILTIN_DEFAULTS_TOML)


class ConfigLoader:
    def __init__(self, defaults: dict = DEFAULTS,
                 user_path: Path = Path.home() / ".config" / "agent" / "config.toml"):
        self.defaults  = defaults
        self.user_path = user_path

    def load(self, repo_path: str) -> dict:
        cfg = deep_copy(self.defaults)
        repo = Path(repo_path) / ".agent" / "config.toml"
        for path in (self.user_path, repo):
            if path.exists():
                self._deep_merge(cfg, tomllib.loads(path.read_text()))
        apply_env_overrides(cfg)        # AGENT__BUDGET__MAX_STEPS=10 → cfg["budget"]["max_steps"]=10
        return cfg

    @classmethod
    def _deep_merge(cls, dst: dict, src: dict) -> None:
        for k, v in src.items():
            if isinstance(v, dict) and isinstance(dst.get(k), dict):
                cls._deep_merge(dst[k], v)
            else:
                dst[k] = v
```

## 23.3 Validate at startup

Use a Pydantic model (or `dataclasses` + manual checks) so a typo in
`.agent/config.toml` fails loudly instead of silently using the
default.

```python
from pydantic import BaseModel, Field

class BudgetCfg(BaseModel):
    model_window:   int = Field(gt=0)
    reply_reserve:  int = Field(gt=0)
    system_reserve: int = Field(ge=0)
    tools_reserve:  int = Field(ge=0)
    max_steps:      int = Field(gt=0, le=200)
    max_retries:    int = Field(gt=0, le=20)
    max_cost_usd_per_task: float = Field(gt=0)

class AgentConfig(BaseModel):                       # pydantic sketch; canonical dataclass version is in Coding steps below
    repo:      RepoCfg
    index:     IndexCfg
    models:    dict[str, str]
    budget:    BudgetCfg
    sandbox:   SandboxCfg
    safety:    SafetyCfg
    secrets:   SecretsCfg
    telemetry: TelemetryCfg
    lsp:       dict[str, list[str]]
    prompt:    PromptCfg
```

## 23.4 Migration path

For each existing constant in sections 1–22, replace:

```python
# old
DENY_COMMANDS = {"rm", "mkfs", ...}

# new
from agent.config import CFG
DENY_COMMANDS = set(CFG.safety.deny_commands)
```

One module, `agent/config.py`, exports a frozen `CFG` singleton built
at import time.

## 23.5 Pitfalls

```text
- Defaults silently used on typo  → validate with pydantic; fail at startup
- Secrets in config.toml          → keep API keys in env / OS keyring,
                                    NOT in .agent/config.toml (which often
                                    gets committed)
- Per-repo config not committed   → add `.agent/config.toml` to git;
                                    keep `.agent/secrets.toml` in .gitignore
- Env overrides poorly documented → `agent config --show` should print
                                    final merged config + source of each key
- Config drift across sub-agents  → snapshot CFG at agent_loop start and
                                    pass it down; don't re-load mid-task
```

## Coding steps (class-based reference implementation)

**Default = free / offline:** TOML on disk via stdlib `tomllib` +
env-var overrides (no extra dep). Paid swap = HashiCorp Vault / AWS
Secrets Manager backend implementing the same `SecretSource` ABC.

Configuration is **three cooperating classes** behind a single
`ConfigLoader().load(repo)` entry point.

### Step 0 — schema

```python
@dataclass(frozen=True)
class RepoConfig:
    name: str; language: str; framework: str; test_cmd: list[str]

@dataclass(frozen=True)
class AgentConfig:
    repo:     RepoConfig
    index:    IndexConfig            # §1
    rag:      RagConfig              # §2
    llm:      LlmConfig              # §17
    safety:   SafetyConfig           # §8
    # … frozen after load; pass slices to components
```

### Step 1 — `TomlLoader`

```python
class TomlLoader:
    """Load TOML from disk; missing file → {}."""
    def load_file(self, path: str) -> dict: ...
```

### Step 2 — `EnvOverrides`

```python
class EnvOverrides:
    """Apply CFG_LLM__MODEL=value style env-var overrides (double-underscore = nested)."""
    def apply(self, cfg: dict) -> dict: ...
```

### Step 3 — `ConfigLoader` (orchestrator)

```python
class ConfigLoader:
    """Merge defaults < per-repo < env-vars; validate; freeze."""
    def __init__(self):
        self._toml, self._env = TomlLoader(), EnvOverrides()
    def load(self, repo: str = ".") -> AgentConfig:
        cfg = self._toml.load_file("prompts/defaults.toml")
        cfg = merge(cfg, self._toml.load_file(f"{repo}/.agent/config.toml"))
        cfg = self._env.apply(cfg)
        return AgentConfig(**cfg)        # pydantic / dataclass validation
```

### Step 4 — wire it up

```python
# inside CLI.__init__  (per README §Final composition)
self._cfg = ConfigLoader().load(repo=self.repo_root)   # frozen; never mutate
# Pass slices down: self._cfg.repo, self._cfg.llm, self._cfg.rag, …
```

### Class-responsibility cheatsheet

| Class          | Owns                              | Swap when                       |
|----------------|-----------------------------------|---------------------------------|
| `AgentConfig`  | Frozen typed root                 | Add a new sub-config slice      |
| `TomlLoader`   | TOML on disk                      | YAML / JSON file format         |
| `EnvOverrides` | Env-var → nested dict             | Hierarchical overlay (k8s)      |
| `ConfigLoader` | Merge order + validation + freeze | Vault / AWS Secrets Manager     |

### Class diagram

```text
        ┌────────────────┐
        │   ConfigLoader   │  ── load(repo) → AgentConfig (frozen)
        └─┬─────┬───────┘
          │     │
          ▼     ▼
  ┌─────────┐  ┌───────────┐
  │TomlLoader│  │EnvOverrides│
  │ (disk)   │  │  (os.env)  │
  └─────────┘  └───────────┘

  Legend:  ◇── owns / composes
```

