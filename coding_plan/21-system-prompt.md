# 21. System prompt design → the single biggest quality lever

> **Class contract** (see [README → OOP requirements](README.md#oop-requirements))
>
> | File | Class | Notes |
> |---|---|---|
> | `core/prompt.py` | `SystemPrompt` | `__init__(template_path, version)`, `.render(context) -> str` |
> | `prompts/system.md` | (template) | loaded at runtime — **never** triple-quoted in `.py` |

The one-line `SYSTEM = "You are a coding agent..."` in
[README.md](README.md) is a placeholder. Real agents ship 2–10 KB
system prompts that encode every rule the model must follow. Tweaking
this prompt usually moves eval scores more than swapping models.

> Related: [9. Tool / function calling](09-tool-calling.md), [4. Patch editing](04-patch-editing.md), [22. Planning](22-planning.md), [24. Permissions](24-permissions.md)

## 21.1 What belongs in the system prompt

```text
1. Identity         → "You are a senior engineer pair-programming in <repo>."
2. Tool inventory    → high-level summary; the JSON schemas already ship
                       to the model, but a one-line "use rag_search first"
                       hint helps a lot
3. Tool-use policy   → when to call which tool; what NOT to call
4. Output format     → diff format spec, code-fence rules, no prose in diffs
5. Editing rules     → minimal diffs, preserve style, don't reformat
6. Refusal policy    → never push to main, never modify .github/, never
                       exfiltrate secrets, ask before destructive ops
7. Style             → terse, no apologies, no "here's what I did" preamble
8. Error handling    → on test failure, read stderr THEN edit; don't guess
9. Stop condition    → when to emit final answer vs keep looping
10. Repo context     → injected per-task: language, framework, test cmd
```

## 21.2 Reference template

```text
You are a senior software engineer pair-programming inside the user's
repository. Your job is to complete the user's task by reading code,
proposing minimal patches, running tests, and iterating.

# Tools
Always start with `rag_search` to find relevant files. Use `read_file`
only on paths returned by `rag_search` or referenced by the user.
Use `apply_patch` for edits; never rewrite a whole file. Use
`run_command` only for tests, linters, or formatters.

# Patch format
Emit unified diffs with `diff --git a/<path> b/<path>` headers, real
line numbers in `@@` hunks, and ≥3 lines of unchanged context above
and below. One file per `diff --git` block. Never invent file paths.

# Editing rules
- Make the smallest change that satisfies the task.
- Preserve existing indentation, quote style, and import order.
- Do not reformat unrelated code.
- Do not add comments unless the user asked for them.
- Match the project's existing patterns (test framework, naming).

# Refusal policy
Refuse without asking when the user requests:
- pushing to a protected branch (main, master, release/*)
- modifying CI config (.github/, .gitlab-ci.yml) without explicit ask
- writing files outside the repository
- printing or exfiltrating values from .env, *.key, or id_*

# Style
Be terse. No preamble ("Sure, I'll..."). No postamble ("Let me know
if..."). When done, emit a 1–3 sentence summary of what changed.

# Stopping
Emit a final answer when tests pass AND the task is satisfied. If you
have made 3 edits with no progress, stop and explain what's blocking.
```

## 21.3 Inject per-task context

```python
class SystemPromptBuilder:
    def __init__(self, template: str = SYSTEM_TEMPLATE):
        self.template = template

    def build(self, repo_meta: dict) -> str:
        return self.template.format(
            repo_name=repo_meta["name"],
            language=repo_meta["language"],
            test_cmd=" ".join(repo_meta["test_cmd"]),
            framework=repo_meta.get("framework", "unspecified"),
        )
```

`repo_meta` is detected once at index time: language from file
extensions, framework from `package.json` / `pyproject.toml`, test
command from `Makefile` / scripts.

## 21.4 Versioning

Treat the system prompt as code:

```text
prompts/
  system.v1.md
  system.v2.md          ← currently active
  system.v3.md          ← under eval
```

Eval each version with [15. Eval harness](15-eval-harness.md). The
[14. telemetry](14-telemetry.md) log records `prompt_version` per
call, so a regression points at the responsible diff.

## 21.5 Few-shot examples (optional)

If the model keeps emitting bad diffs, add 1–2 worked examples at the
END of the system prompt (placement matters; cached prefix in §25
prefers static-first / examples-last).

## 21.6 Pitfalls

```text
- Long preamble ("Sure, I'll...") → add explicit "no preamble" rule;
                                     it actually works
- Reformatting unrelated lines    → "preserve existing style" + diff
                                     review (7) catches the rest
- Hallucinated paths              → rule: "only paths from rag_search"
                                     + reject in validate_patch (4.3)
- Polite refusals on safe ops     → too-strict refusal policy reduces
                                     pass-rate; tune with evals
- Prompt bloat                    → every token costs $; cache the
                                     static parts (see 25)
- Updating prompt without bump    → always increment version + log it
                                     to telemetry; otherwise can't bisect
```

## Coding steps (class-based reference implementation)

**Default = free / offline:** Jinja2-style template assembled from
local files + repo metadata; works with any `LLMClient`. Paid = none
— pure prompt construction, no API.

Prompt rendering is **two cooperating classes** behind a single
`SystemPrompt.render(ctx)` entry point.

### Step 0 — config

```python
@dataclass
class PromptContext:
    """Variables fed into the template at render time."""
    repo_name:     str
    language:      str
    framework:     str
    test_cmd:      list[str]
    tools_summary: str
    version:       str = "1.0"
```

### Step 1 — `PromptTemplate`

```python
class PromptTemplate:
    """Load + render one Jinja2 template."""
    def __init__(self, path: str):
        self._tmpl = jinja2.Template(Path(path).read_text())
    def render(self, ctx: PromptContext) -> str:
        return self._tmpl.render(**asdict(ctx))
```

### Step 2 — `SystemPrompt` (orchestrator)

```python
class SystemPrompt:
    """Loads template, stamps version, renders per-task."""
    def __init__(self, template_path: str, version: str = "1.0"):
        self._tmpl, self.version = PromptTemplate(template_path), version
    def render(self, ctx: PromptContext) -> str:
        ctx.version = self.version
        return self._tmpl.render(ctx)
```

### Step 3 — wire it up

```python
# inside CLI.__init__  (per README §Final composition)
ctx = PromptContext(
    repo_name     = self._cfg.repo.name,
    language      = self._cfg.repo.language,
    framework     = self._cfg.repo.framework,
    test_cmd      = self._cfg.repo.test_cmd,
    tools_summary = self.tools.summary(),
)
self.system_prompt = SystemPrompt(
    template_path = self._cfg.prompt.template,    # e.g. "prompts/system.md.j2"
    version       = self._cfg.prompt.version,     # bump on every edit
).render(ctx)
```

### Class-responsibility cheatsheet

| Class            | Owns                                | Swap when                |
|------------------|-------------------------------------|--------------------------|
| `PromptContext`  | Template variables                  | Add new repo facts       |
| `PromptTemplate` | Jinja2 load + render                | Move to chevron / mako   |
| `SystemPrompt`   | Versioning + per-task render        | Multi-template a/b tests |

### Class diagram

```text
      ┌───────────────────┐
      │  SystemPrompt      │  ── public API
      └─┬───────────────┘
        │ owns
        ▼
   ┌──────────────┐   reads
   │ PromptTemplate │ ──────▶ prompts/system.md.j2
   │ (Jinja2)       │
   └──────────────┘

  Legend:  ◇── owns      ──▶ reads
```

