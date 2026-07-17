# 18. MCP integration → plug in external tool servers

> **Class contract** (see [README → OOP requirements](README.md#oop-requirements))
>
> | File | Class | Notes |
> |---|---|---|
> | `integrations/mcp/client.py` | `McpClient` | speaks MCP protocol to one server |
> | `integrations/mcp/client.py` | `McpToolAdapter(Tool)` | wraps a remote MCP tool as a local `Tool` |
> | `integrations/mcp/registry.py` | `McpRegistry` | discovers servers, emits adapters into `ToolRegistry` |
>
> Wired in `CLI.__init__` via `McpRegistry(...).register_into(tools)`.

[Model Context Protocol](https://modelcontextprotocol.io/) is an open
spec for "tool servers" that any agent can connect to. Instead of
hard-coding every integration (GitHub, Postgres, Slack, your internal
service), point the agent at an MCP server and its tools appear in the
TOOLS list automatically.

> Related: [9. Tool / function calling](09-tool-calling.md), [12. Secret redaction](12-secret-redaction.md)

```text
agent ──stdio/HTTP──▶ MCP server (github)
       ──stdio/HTTP──▶ MCP server (postgres)
       ──stdio/HTTP──▶ MCP server (your-internal-API)
                          │
                          └─ each exposes: tools/list, tools/call,
                                          resources/list, prompts/list
```

## 18.1 Connect to an MCP server

```python
# pseudo-code; use the official `mcp` SDK
from mcp import ClientSession, StdioServerParameters

server = StdioServerParameters(command="mcp-server-github", args=[])
async with ClientSession(server) as session:
    await session.initialize()
    listed = await session.list_tools()
    # → [Tool(name="create_issue", input_schema=...), ...]
```

## 18.2 Merge MCP tools into the dispatcher

```python
class McpToolLoader:
    def __init__(self, session):
        self.session = session

    def load(self) -> tuple[list[dict], dict]:
        tools, dispatch = [], {}
        for t in self.session.list_tools_sync():
            # namespace to avoid collisions (see 9.5 pitfalls)
            name = f"{self.session.name}.{t.name}"
            tools.append({
                "name": name,
                "description": t.description,
                "input_schema": t.input_schema,
            })
            dispatch[name] = lambda **kw, _t=t.name: self.session.call_tool_sync(_t, kw)
        return tools, dispatch

# combine with built-in tools from section 9.3
mcp_tools, mcp_dispatch = McpToolLoader(session).load()
TOOLS    = BUILTIN_TOOLS    + mcp_tools
DISPATCH = {**builtin_dispatch, **mcp_dispatch}
```

## 18.3 Security boundary

Every MCP server is third-party code. Treat its outputs the same as
the LLM's:

```text
- Run the MCP server inside the sandbox (11) when possible
- Pass MCP tool results through redact() (12) before showing the LLM
- Validate every result against the declared output_schema
- Per-server allowlist: which tools is the LLM permitted to call?
```

## 18.4 Pitfalls

```text
- Tool name collisions             → namespace with server name
- Slow servers block agent loop    → call MCP tools with a timeout
- Server returns unbounded data    → truncate before re-feeding the LLM (9.4)
- Server reads env vars            → leaks secrets to the server process;
                                      pass only what's needed
- Schema drift on server upgrade   → re-fetch tools/list at session start
```

## Coding steps (class-based reference implementation)

**Default = free / offline:** local stdio MCP servers (e.g.
`mcp-server-filesystem`, `mcp-server-fetch`) — all open-source
MIT/Apache. Paid swap = managed MCP gateways (Anthropic Workbench, etc.).

MCP integration is **four cooperating classes** behind a single
`McpRegistry.register_into(tools)` entry point that discovers servers and
wraps each remote tool as a local `Tool`.

### Step 0 — config

```python
@dataclass
class McpServerConfig:
    """One MCP server spec (stdio JSON-RPC)."""
    name: str
    command: str
    args: list[str]            = field(default_factory=list)
    env:  dict[str, str]       = field(default_factory=dict)
    allowed_tools: set[str] | None = None   # None = allow all
```

### Step 1 — `McpClient`

```python
class McpClient:
    """Speaks MCP JSON-RPC over stdio to one server process."""
    def __init__(self, cfg: McpServerConfig):
        self.cfg, self.proc = cfg, None
    async def start(self) -> None: ...                      # initialize handshake
    async def list_tools(self) -> list[dict]: ...           # tools/list
    async def call_tool(self, name: str, args: dict) -> str: ...   # tools/call
```

### Step 2 — `McpToolAdapter(Tool)`

```python
class McpToolAdapter(Tool):
    """Wraps one remote MCP tool as a local `Tool` so the agent loop
    treats it the same as built-in tools (§9)."""
    def __init__(self, server: str, spec: dict, client: McpClient):
        self.name   = f"{server}.{spec['name']}"
        self.schema = spec["inputSchema"]
        self._client, self._tool = client, spec["name"]
    async def run(self, **kwargs) -> str:
        out = await self._client.call_tool(self._tool, kwargs)
        return out if len(out) <= 4000 else out[:4000] + "…(truncated)"
```

### Step 3 — `McpRegistry` (orchestrator)

```python
class McpRegistry:
    """Discover + manage MCP servers; emit Tools into ToolRegistry."""
    def __init__(self, cfgs: list[McpServerConfig]):
        self.cfgs, self.clients = cfgs, {}
    async def register_into(self, tools: ToolRegistry) -> None:
        for cfg in self.cfgs:
            client = McpClient(cfg); await client.start()
            self.clients[cfg.name] = client
            for spec in await client.list_tools():
                if cfg.allowed_tools and spec["name"] not in cfg.allowed_tools:
                    continue
                tools.register(McpToolAdapter(cfg.name, spec, client))
```

### Step 4 — wire it up

Wiring lives in `CLI.__init__` (per [README §Final composition](README.md#final-composition-the-wiring))
— no free functions in the public API (OOP rule #6).

```python
# inside CLI.__init__
servers = [McpServerConfig(name=s.name, command=s.command, args=s.args)
           for s in self._cfg.mcp.servers]
await McpRegistry(servers).register_into(self.tools)
```

### Class-responsibility cheatsheet

| Class             | Owns                                  | Swap when                        |
|-------------------|---------------------------------------|----------------------------------|
| `McpServerConfig` | One server's spawn command + ACL      | Multi-tenant ACLs                |
| `McpClient`       | JSON-RPC over stdio to one server     | gRPC / WebSocket transports      |
| `McpToolAdapter`  | Bridge remote tool → local `Tool`     | Streaming tool results (§13)     |
| `McpRegistry`     | Lifecycle + ACL + ToolRegistry inject | Hot-reload server set            |

### Class diagram

```text
              ┌────────────────────┐
              │   McpRegistry      │  ── orchestrator
              └─┬──────┬─────────┘
                │ manages
                ▼
        ┌────────────────┐   spawns
        │  McpClient[]      │ ───────▶ stdio JSON-RPC
        │  (one per server) │           server process
        └──────┬──────────┘
               │ list_tools()
               ▼
        ┌────────────────────┐    register()
        │ McpToolAdapter[]    │ ─────────▶  ToolRegistry (§9)
        │ (Tool subclasses)   │
        └────────────────────┘

  Legend:  ◇── owns / composes      ──▶ produces
```

