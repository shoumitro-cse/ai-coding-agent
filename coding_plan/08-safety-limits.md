# 8. Safety limits → avoid deleting files accidentally

> **Class contract** (see [README → OOP requirements](README.md#oop-requirements))
>
> | File | Class | Notes |
> |---|---|---|
> | `safety/gate.py` | `SafetyGate` | `__init__(permissions, ignore)`, `.check_path(p)` / `.check_command(c) -> Decision` |
> | `safety/permissions.py` | `PermissionPolicy` | per-tool allow/ask/deny — see [24](24-permissions.md) |
> | `safety/ignore.py` | `IgnoreMatcher` | `.agentignore` matcher — see [24](24-permissions.md) |

Safety limits prevent your agent from running destructive commands
without confirmation.

> **Important:** the command denylist below is a *first* line of
> defense, not the only one. It is **trivially bypassable**
> (`python -c "..."`, `bash -c "..."`, shell aliases, etc.). The real
> isolation lives in [11. Sandboxed execution](11-sandboxed-execution.md).

> Related: [4. Patch editing](04-patch-editing.md), [5. Terminal execution](05-terminal-execution.md), [11. Sandboxed execution](11-sandboxed-execution.md)

## 8.1 Things to guard against

```text
- rm -rf, deleting files outside the repo
- git push --force, git reset --hard
- Writing to system paths (/etc, /usr, ~/.ssh)
- Running unknown shell commands
- Editing files outside the workspace
```

## 8.2 Path safety check

```python
from pathlib import Path


class PathPolicy:
    """Refuse writes outside the repo (symlink-safe)."""

    def __init__(self, repo_root: str):
        self.repo = Path(repo_root).resolve()

    def is_safe(self, target: str) -> bool:
        try:
            Path(target).resolve().relative_to(self.repo)
            return True
        except ValueError:
            return False
```

## 8.3 Command allowlist / denylist

```python
class CommandPolicy:
    DENY_COMMANDS = {"rm", "mkfs", "dd", "shutdown", "reboot"}
    DENY_PATTERNS = ("rm -rf", "git push --force",
                     "git reset --hard", ":(){:|:&};:")

    def check(self, cmd: list[str]) -> tuple[bool, str]:
        if not cmd:
            return False, "Empty command"
        if cmd[0] in self.DENY_COMMANDS:
            return False, f"Command '{cmd[0]}' is blocked"
        full = " ".join(cmd)
        for bad in self.DENY_PATTERNS:
            if bad in full:
                return False, f"Pattern '{bad}' is blocked"
        return True, "ok"
```

## 8.4 Confirmation wrapper for risky actions

```python
class ConfirmingRunner:
    def __init__(self, runner, policy: CommandPolicy,
                 *, auto_approve: bool = False):
        self.runner, self.policy, self.auto_approve = runner, policy, auto_approve

    def run(self, cmd: list[str]) -> dict:
        ok, reason = self.policy.check(cmd)
        if not ok:
            return {"success": False, "error": reason}
        if not self.auto_approve:
            if input(f"Run `{' '.join(cmd)}`? [y/N] ").lower() != "y":
                return {"success": False, "error": "User rejected"}
        return self.runner.run(cmd)
```

## 8.5 Safer file write

```python
class SafeWriter:
    def __init__(self, path_policy: PathPolicy):
        self.policy = path_policy

    def write(self, path: str, content: str) -> None:
        if not self.policy.is_safe(path):
            raise PermissionError(f"Refusing to write outside repo: {path}")
        target = Path(path)
        # backup before overwrite (bytes so binary files survive intact)
        if target.exists():
            backup = target.with_suffix(target.suffix + ".bak")
            backup.write_bytes(target.read_bytes())
        target.write_text(content, encoding="utf-8")
```

## 8.6 Safe edit loop

```text
1. Validate path is inside repo
2. Backup existing file
3. Apply patch
4. Show diff
5. Ask for confirmation (unless auto-approve)
6. Run tests
7. Commit or revert
```

## Pitfalls

```text
- One mega-rule that's never updated   → small composable PolicyRule classes; unit-test each
- Auto-approve a destructive command   → deny-by-default for `rm -rf`, `git push --force`, `:(){:|:&};:`
- Path traversal via `..`              → resolve symlinks + assert under repo_root
- LLM lies about what it ran           → record argv at the gate, not in the model's text reply
- TTL auto-mode lasts forever          → expire on every CLI restart; never persist
- Deny without a reason                → every PermissionDecision carries `reason` for the audit log
- Tools added later bypass the gate    → SafetyGate sits in front of `Tool.run()`, not in callers
```

## Coding steps (class-based reference implementation)

**Default = free / offline:** pure-Python policy classes (no external
service, no API key). The `PolicyBackend` ABC lets you swap in OPA /
Cedar later without touching the loop.

Safety is **five cooperating classes** behind a single
`SafetyGate.check(tool, args)` entry point. Reused by
[24. Permissions](24-permissions.md) for the user-facing rules.

### Step 0 — dataclasses

```python
@dataclass
class SafetyConfig:
    repo_root:       str
    blocked_argvs:   list[list[str]]
    max_command_sec: int = 30
    max_writes:      int = 50
    max_total_bytes: int = 5_000_000
```

### Step 1 — `PathPolicy`

```python
class PathPolicy:
    """Reject paths outside repo_root, symlink escapes, .git internals."""
    def __init__(self, repo_root: str): self.root = Path(repo_root).resolve()
    def check(self, path: str) -> None: ...   # raises PolicyDenied
```

### Step 2 — `CommandPolicy`

```python
class CommandPolicy:
    """Block known-bad argvs (rm -rf /, git push --force, fork bomb)."""
    def __init__(self, blocked: list[list[str]]): self.blocked = blocked
    def check(self, argv: list[str]) -> None: ...
```

### Step 3 — `RateLimiter`

```python
class RateLimiter:
    """Cap writes/sec, total bytes written, total tool calls per session."""
    def __init__(self, cfg: SafetyConfig): ...
    def note_write(self, n_bytes: int) -> None: ...
    def note_call(self, tool: str) -> None: ...
```

### Step 4 — `AuditLog`

```python
class AuditLog:
    """Append-only JSONL of every gate decision."""
    def __init__(self, path: str = ".agent/audit.jsonl"): ...
    def record(self, tool: str, args: dict, decision: str, reason: str) -> None: ...
```

### Step 5 — `SafetyGate` (orchestrator)

```python
class SafetyGate:
    """Front gate every Tool.run() must pass. No free function escape hatch."""
    def __init__(self, cfg: SafetyConfig, perms: PermissionPolicy):
        self._path = PathPolicy(cfg.repo_root)
        self._cmd  = CommandPolicy(cfg.blocked_argvs)
        self._rate = RateLimiter(cfg)
        self._log  = AuditLog()
        self._perms = perms
    def check_command(self, argv: list[str]) -> None: ...
    def check_write(self, path: str, n_bytes: int) -> None: ...
    def check_tool(self, tool: str, args: dict) -> None: ...
```

### Step 6 — wire it up

```python
# inside CLI.__init__  (per README §Final composition)
self.safety = SafetyGate(self._cfg.safety, self.permissions)   # §24
# Every Tool gets `self.safety` injected; loop calls safety.check_tool()
# before invoking Tool.run(). No path bypasses the gate.
```

### Class-responsibility cheatsheet

| Class           | Owns                              | Swap when                  |
|-----------------|-----------------------------------|----------------------------|
| `PathPolicy`    | Repo-root containment             | Multi-repo workspaces      |
| `CommandPolicy` | Argv blocklist                    | Allow-list mode            |
| `RateLimiter`   | Per-session call/byte budgets     | Shared cross-session quota |
| `AuditLog`      | JSONL of decisions                | OTel → Honeycomb / SIEM    |
| `SafetyGate`    | Compose + single check entry      | OPA / Cedar policy backend |

### Class diagram

```text
           ┌───────────────────┐
           │    SafetyGate      │  ── check(tool, args)
           └─┬───┬─────┬─────┬──┘
             │   │     │     │
             ▼   ▼     ▼     ▼
      ┌────────┐ ┌──────────┐ ┌─────────┐ ┌───────┐
      │PathPol │ │ CommandPol│ │RateLimit│ │AuditLog│
      └────────┘ └──────────┘ └─────────┘ └───────┘
                                                  ▲
                  records every decision           │
  ───────────────────────────────────────────────────────────────────────────────┘

  Legend:  ◇── owns / composes
```

