# 5. Terminal execution → run tests and commands

> **Class contract** (see [README → OOP requirements](README.md#oop-requirements))
>
> | File | Class | Notes |
> |---|---|---|
> | `tools/run_shell.py` | `RunShellTool(Tool)` | `__init__(sandbox: Sandbox, gate: SafetyGate, indexer: Indexer)` |
> | `sandbox/policy.py` | `Sandbox` (ABC) | injected here — implementation lives in [11](11-sandboxed-execution.md) |

Run shell commands (tests, linters, build steps) and feed the output
back to the LLM.

> **Important:** the `subprocess` runner below executes on the host.
> In production, route every call through the
> [11. Sandboxed execution](11-sandboxed-execution.md) wrapper.

> Related: [4. Patch editing](04-patch-editing.md), [8. Safety limits](08-safety-limits.md), [11. Sandboxed execution](11-sandboxed-execution.md)

```text
LLM decides command
  ↓
Run in subprocess (or sandbox)
  ↓
Capture stdout + stderr + exit code
  ↓
Send result back to LLM
```

## 5.1 Simple runner

```python
import subprocess


class SimpleRunner:
    """Stdlib `subprocess.run` wrapper. Production swap → §11 `Sandbox`."""

    def __init__(self, cwd: str, timeout: int = 60):
        self.cwd, self.timeout = cwd, timeout

    def run(self, cmd: list[str]) -> dict:
        try:
            r = subprocess.run(cmd, cwd=self.cwd, capture_output=True,
                               text=True, timeout=self.timeout)
            return {"success":   r.returncode == 0,
                    "exit_code": r.returncode,
                    "stdout":    r.stdout,
                    "stderr":    r.stderr}
        except subprocess.TimeoutExpired:
            msg = f"Command timed out after {self.timeout}s"
            return {"success": False, "exit_code": -1,
                    "stdout": "", "stderr": msg, "error": msg}
```

Usage:

```python
runner = SimpleRunner(cwd="/path/to/repo")
result = runner.run(["pytest", "-q"])
print(result["stdout"])
```

## 5.2 Test-fix loop pattern

```text
1. Apply patch
2. Run tests
3. If failed → send stderr back to LLM
4. LLM generates new patch
5. Repeat (max N retries)
```

## Pitfalls

```text
- Blocking read on a hung child         → PTY + select() with a timeout, not subprocess.communicate()
- Output flooding the LLM context       → truncate stdout to head+tail with byte cap (see 10)
- Long-running test process never quits → hard timeout + SIGKILL the process group
- Inheriting parent env (secrets!)      → explicit allow-list of env vars; default = minimal PATH
- Working dir leaks across tools        → always pass cwd explicitly; never rely on os.getcwd()
- Interactive prompts (sudo, ssh)       → detect and abort; never feed automated answers
- Quoting nightmares with shell=True    → always pass argv list; shell=True is opt-in only
```

## Coding steps (class-based reference implementation)

**Default = free / offline:** stdlib `subprocess` with PTY via the
`pty` module + `resource.setrlimit` ulimits; no Docker required for
the basic profile. Recommended upgrade = `DockerSandbox`
([11](11-sandboxed-execution.md)) when the repo can't be trusted.

Terminal execution is **four cooperating classes** behind a single
`RunShellTool.run(cmd)` entry point. The same `Sandbox` ABC from
§11 is reused so the upgrade is a one-line swap.

### Step 0 — config + result dataclass

```python
@dataclass
class ShellConfig:
    cwd:           str
    timeout_sec:   int   = 30
    max_bytes_out: int   = 64_000
    env_allowlist: list[str] = field(default_factory=lambda: ["PATH", "HOME", "LANG"])
    shell:         bool  = False

@dataclass
class ShellResult:
    cmd:        list[str]
    exit_code:  int
    stdout:     str
    stderr:     str
    duration_s: float
    timed_out:  bool
```

### Step 1 — `EnvSanitiser`

```python
class EnvSanitiser:
    """Project the parent env down to a small allow-list."""
    def __init__(self, allowlist: list[str]):
        self.allowlist = set(allowlist)
    def project(self) -> dict[str, str]:
        return {k: v for k, v in os.environ.items() if k in self.allowlist}
```

### Step 2 — `OutputTruncator`

```python
class OutputTruncator:
    """Cap stdout/stderr to head+tail bytes for LLM-friendly returns."""
    def __init__(self, max_bytes: int):
        self.max_bytes = max_bytes
    def truncate(self, text: str) -> str: ...   # head, tail, separator
```

### Step 3 — `PtyRunner`

```python
class PtyRunner:
    """Run a command on a PTY with a hard timeout; SIGKILL on overrun."""
    def __init__(self, cfg: ShellConfig, env: EnvSanitiser):
        self.cfg, self.env = cfg, env
    def run(self, argv: list[str]) -> ShellResult: ...
```

### Step 4 — `RunShellTool(Tool)` (orchestrator)

```python
class RunShellTool(Tool):
    """Tool adapter the agent loop calls; gated by SafetyGate (§8)."""
    name   = "run_command"
    schema = {"cmd": "str|list[str]", "timeout_sec": "int|null"}
    def __init__(self, cfg: ShellConfig, safety: SafetyGate):
        self._runner = PtyRunner(cfg, EnvSanitiser(cfg.env_allowlist))
        self._trunc  = OutputTruncator(cfg.max_bytes_out)
        self._safety = safety
    def run(self, cmd, timeout_sec=None) -> dict:
        argv = cmd if isinstance(cmd, list) else shlex.split(cmd)
        self._safety.check_command(argv)
        res = self._runner.run(argv)
        return {**asdict(res),
                "stdout": self._trunc.truncate(res.stdout),
                "stderr": self._trunc.truncate(res.stderr)}
```

### Step 5 — wire it up

```python
# inside CLI.__init__  (per README §Final composition)
shell_cfg = self._cfg.shell                              # ShellConfig slice
self.tools.register(RunShellTool(shell_cfg, self.safety))
# Upgrade swap (one line):
# self.tools.register(SandboxedShellTool(DockerSandbox(…)))   # §11
```

### Class-responsibility cheatsheet

| Class             | Owns                              | Swap when                      |
|-------------------|-----------------------------------|--------------------------------|
| `ShellConfig`     | timeout / env / size limits       | Per-tool overrides             |
| `EnvSanitiser`    | env allow-list projection         | Multi-profile env layering     |
| `OutputTruncator` | head+tail byte cap                | Smart line-aware truncation    |
| `PtyRunner`       | PTY + timeout + SIGKILL           | Replace with `DockerSandbox`   |
| `RunShellTool`    | Tool adapter + safety hookup      | Swap to sandboxed variant      |

### Class diagram

```text
        ┌────────────────┐
        │  RunShellTool   │  ── Tool adapter (§9)
        └─┬─────┬──────┘
          │     │
          ▼     ▼
   ┌──────────┐  ┌───────────────┐
   │ PtyRunner │  │ OutputTruncator│
   └─┬──────┘  └───────────────┘
     │ owns
     ▼
  ┌─────────────┐    upgrade swap
  │ EnvSanitiser  │ ═════════▶ DockerSandbox (§11)
  └─────────────┘

  Legend:  ◇── owns      ═══▶ optional / one-line swap
```

