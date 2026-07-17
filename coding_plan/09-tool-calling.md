# 9. Tool / function calling → let the LLM drive the agent

> **Class contract** (see [README → OOP requirements](README.md#oop-requirements))
>
> | File | Class | Notes |
> |---|---|---|
> | `tools/base.py` | `Tool` (ABC / `Protocol`) | `name`, `schema`, `run(**kwargs)` |
> | `tools/__init__.py` | `ToolRegistry` | `__init__(tools: list[Tool])`, `.dispatch(name, args) -> ToolResult` |
> | `core/loop.py` | `AgentLoop` | the tool-calling loop itself — DI: `LLMClient`, `ToolRegistry`, `SafetyGate`, `ConversationMemory`, `ContextBudget` |
>
> Every concrete tool (`ReadFileTool`, `WriteFileTool`,
> `RunShellTool`, `RagSearchTool`, `AstQueryTool`, `GitOpsTool`,
> `McpToolAdapter`) is a class implementing `Tool`.

Sections 1–8 give you primitives. Tool calling is the wire that lets the
LLM actually invoke them. Without it, the LLM can only emit prose and
you're back to brittle string parsing.

> Related: [8. Safety limits](08-safety-limits.md), [10. Context budgeting](10-context-budgeting.md), [11. Sandboxed execution](11-sandboxed-execution.md), [12. Secret redaction](12-secret-redaction.md)

```text
LLM message
  ↓
Model emits tool_call(name, args_json)
  ↓
Validate args against JSON schema
  ↓
Dispatch to Python function
  ↓
Capture result (truncated, redacted)
  ↓
Append as tool_result message
  ↓
Loop until model emits final answer or max_steps
```

## 9.1 Define a tool schema

OpenAI / Anthropic / Ollama all accept the same JSON-schema shape. One
schema per primitive from sections 1–8.

```python
TOOLS = [
    {
        "name": "rag_search",
        "description": "Search the repo index for chunks relevant to a query.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "k":     {"type": "integer", "minimum": 1, "maximum": 20, "default": 8},
            },
            "required": ["query"],
        },
    },
    {
        "name": "read_file",
        "description": "Read a file inside the repo. Returns up to 4000 lines.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path":       {"type": "string"},
                "start_line": {"type": "integer", "minimum": 1},
                "end_line":   {"type": "integer", "minimum": 1},
            },
            "required": ["path"],
        },
    },
    {
        "name": "apply_patch",
        "description": "Apply a unified diff. Returns success + touched paths.",
        "input_schema": {
            "type": "object",
            "properties": {"patch": {"type": "string"}},
            "required": ["patch"],
        },
    },
    {
        "name": "run_command",
        "description": "Run a shell command in the sandbox (see section 11).",
        "input_schema": {
            "type": "object",
            "properties": {
                "cmd":     {"type": "array", "items": {"type": "string"}},
                "timeout": {"type": "integer", "default": 60},
            },
            "required": ["cmd"],
        },
    },
    {
        "name": "get_diff",
        "description": "Return `git diff` of the working tree.",
        "input_schema": {"type": "object", "properties": {}},
    },
]
```

## 9.2 Validate args before dispatch

Never pass raw LLM JSON straight to a Python function — validate it
first. `jsonschema` keeps it small.

```python
import jsonschema


class SchemaValidator:
    def __init__(self, tools: list[dict]):
        self.schemas = {t["name"]: t["input_schema"] for t in tools}

    def validate(self, name: str, args: dict) -> tuple[bool, str]:
        if name not in self.schemas:
            return False, f"unknown tool: {name}"
        try:
            jsonschema.validate(args, self.schemas[name])
            return True, "ok"
        except jsonschema.ValidationError as e:
            return False, e.message
```

## 9.3 Dispatch table

```python
class ToolDispatcher:
    def __init__(self, repo_path: str, index, sandbox,
                 path_policy: PathPolicy):
        self.repo_path, self.index, self.sandbox = repo_path, index, sandbox
        self.path_policy = path_policy
        self._table = {
            "rag_search":  lambda query, k=8: self.index.search(query, k=k),
            "read_file":   self._read_file,
            "apply_patch": lambda patch: ApplyPatchTool(repo_path).run(patch),
            "run_command": lambda cmd, timeout=60: self.sandbox.run(cmd, timeout=timeout),
            "get_diff":    lambda: {"diff": GitDiff(self.repo_path).diff()},
        }

    def __getitem__(self, name: str):
        return self._table[name]

    def _read_file(self, path: str, start_line: int = 1,
                   end_line: int | None = None):
        if not self.path_policy.is_safe(path):              # §8
            return {"error": "path outside repo"}
        text = Path(self.repo_path, path).read_text(encoding="utf-8", errors="ignore")
        lines = text.splitlines()
        end_line = end_line or min(len(lines), start_line + 4000)
        return {"content": "\n".join(lines[start_line - 1: end_line])}
```

## 9.4 The agent loop with tool calling

```python
class AgentLoop:
    def __init__(self, client, tools: list[dict],
                 dispatch: ToolDispatcher,
                 validator: SchemaValidator,
                 *, max_steps: int = 20, model: str = "claude-sonnet-4"):
        self.client, self.tools, self.dispatch = client, tools, dispatch
        self.validator, self.max_steps, self.model = validator, max_steps, model

    def run(self, messages: list[dict]):
        for _ in range(self.max_steps):
            resp = self.client.messages.create(
                model=self.model, messages=messages,
                tools=self.tools, max_tokens=4000,
            )
            if resp.stop_reason == "end_turn":
                messages.append({"role": "assistant", "content": resp.content})
                return resp.content

            messages.append({"role": "assistant", "content": resp.content})
            tool_results = []
            for block in resp.content:
                if block.type != "tool_use":
                    continue
                ok, reason = self.validator.validate(block.name, block.input)
                if not ok:
                    tool_results.append({"type": "tool_result",
                                         "tool_use_id": block.id,
                                         "content": f"invalid args: {reason}",
                                         "is_error": True})
                    continue
                try:
                    result = self.dispatch[block.name](**block.input)
                except Exception as e:
                    result = {"error": str(e)}
                tool_results.append({"type": "tool_result",
                                     "tool_use_id": block.id,
                                     "content": json.dumps(result)[:8000]})
            messages.append({"role": "user", "content": tool_results})

        raise RuntimeError(f"agent did not finish in {self.max_steps} steps")
```

## 9.5 Pitfalls

```text
- Unbounded tool-call loops          → cap with max_steps
- LLM emits malformed JSON           → schema-validate, return error to LLM
- Huge tool results blow context     → truncate + summarize before re-feeding
- Two tools doing the same thing     → LLM gets confused; keep tool set small
- Side-effecting tools w/o approval  → mark write tools (apply_patch, run_command)
                                       and route through section 8 first
- Tool name collisions across MCP    → namespace tool names: "fs.read_file"
```

## Coding steps (class-based reference implementation)

**Default = free / offline:** JSON-schema validated tool dispatch +
`LocalLLMClient` JSON-in-prompt tool emulation when the model is not
natively function-calling (qwen2.5-coder:7b is, llama3.1:8b is too).
Paid swap = native Anthropic / OpenAI tool-use API — same `Tool` ABC,
transparent to callers.

Tool calling is **five cooperating classes** behind a single
`AgentLoop.step()` entry point that already lives in [`core/loop.py`].

### Step 0 — dataclasses

```python
@dataclass
class ToolCall:
    id:        str
    name:      str
    arguments: dict

@dataclass
class ToolResult:
    id:        str
    output:    str
    is_error:  bool = False
    truncated: bool = False
```

### Step 1 — `Tool` ABC + concrete adapters

```python
class Tool(ABC):
    name:   str
    schema: dict       # JSON Schema for arguments
    @abstractmethod
    def run(self, **kwargs) -> dict | str: ...
```

### Step 2 — `ToolRegistry`

```python
class ToolRegistry:
    """Name → Tool. Owns name uniqueness + JSON-Schema collation."""
    def __init__(self): self._by_name: dict[str, Tool] = {}
    def register(self, tool: Tool) -> None: ...
    def schemas(self) -> list[dict]: ...     # for the LLM tools= field
    def lookup(self, name: str) -> Tool: ...
    def summary(self) -> str: ...            # one-liner per tool for SystemPrompt
```

### Step 3 — `ArgValidator`

```python
class ArgValidator:
    """Validate tool args against the tool's JSON Schema before dispatch."""
    def validate(self, tool: Tool, args: dict) -> dict: ...   # raises ValidationError
```

### Step 4 — `ToolDispatcher`

```python
class ToolDispatcher:
    """Validate → SafetyGate → run → truncate → ToolResult."""
    def __init__(self, registry: ToolRegistry, safety: SafetyGate,
                 truncator: OutputTruncator):
        self._reg, self._safety, self._trunc = registry, safety, truncator
    def dispatch(self, call: ToolCall) -> ToolResult: ...
```

### Step 5 — `JsonToolEmulator` (free local-model fallback)

```python
class JsonToolEmulator:
    """For LLMClients without native tool-use: parse JSON-in-prompt
    output into ToolCall objects and re-inject results as a 'tool' role.
    Active by default when the inner LLM is LocalLLMClient."""
    def __init__(self, registry: ToolRegistry): ...
    def parse(self, text: str) -> list[ToolCall]: ...
    def render_results(self, results: list[ToolResult]) -> str: ...
```

### Step 6 — wire it up

```python
# inside CLI.__init__  (per README §Final composition)
self.tools = ToolRegistry()
self.tools.register(ReadFileTool(...))
self.tools.register(RunShellTool(...))
self.tools.register(ApplyPatchTool(...))
self.tools.register(RagSearchTool(self.rag_pipeline))
# … plus McpRegistry.register_into(self.tools) for MCP servers (§18)

self.dispatcher = ToolDispatcher(self.tools, self.safety,
                                 OutputTruncator(self._cfg.shell.max_bytes_out))
self.emulator   = JsonToolEmulator(self.tools) \
                  if isinstance(self.base_llm, LocalLLMClient) else None
```

### Class-responsibility cheatsheet

| Class             | Owns                                | Swap when                       |
|-------------------|-------------------------------------|---------------------------------|
| `Tool`            | One callable + its JSON Schema      | Add a new tool                  |
| `ToolRegistry`    | Name uniqueness + schema collation  | Multi-namespace tool sets       |
| `ArgValidator`    | JSON-Schema arg validation          | Stricter / typed validation     |
| `ToolDispatcher`  | Validate → safety → run → truncate  | Async / parallel tool calls     |
| `JsonToolEmulator`| JSON-in-prompt for non-native LLMs  | LLM gains native tool-use       |

### Class diagram

```text
          ┌───────────────────┐
          │   ToolDispatcher  │  ── dispatch(call) → ToolResult
          └─┬────┬──────┬─────┘
            │    │      │
            ▼    ▼      ▼
   ┌─────────┐ ┌───────────┐ ┌──────────┐
   │ArgValid  │ │SafetyGate │ │ToolReg   │
   │ (schema) │ │  (§8)     │ │ (lookup) │
   └─────────┘ └───────────┘ └─┬────────┘
                                │ owns
                                ▼
                          Tool[] (RagSearchTool, RunShellTool, …)

   ┌─────────────────────┐   ═══ active when base_llm is LocalLLMClient
   │ JsonToolEmulator     │
   │ (JSON-in-prompt)     │
   └─────────────────────┘

  Legend:  ◇── owns      ═══ optional / auto-selected
```

