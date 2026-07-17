# 19. LSP integration → cross-language go-to-def / find-refs

> **Class contract** (see [README → OOP requirements](README.md#oop-requirements))
>
> | File | Class | Notes |
> |---|---|---|
> | `integrations/lsp/client.py` | `LspClient` | pyright/tsserver wrapper |
> | `integrations/lsp/enrich.py` | `LspEnricher` | feeds go-to-def / find-refs into `AstQueryTool` ([03](03-ast-parsing.md)) |

[Section 3](03-ast-parsing.md) only handles Python. Writing one parser
per language is a tarpit. Talk to the **Language Server Protocol**
servers that VS Code already ships with — `pyright`, `tsserver`,
`gopls`, `rust-analyzer`, `clangd`, etc. They give you semantics-aware
go-to-def, find-references, hover types, and completions for free.

> Related: [3. AST parsing](03-ast-parsing.md), [9. Tool / function calling](09-tool-calling.md)

```text
agent ──JSON-RPC──▶ LSP server (per language)
                      │
                      ├─ textDocument/definition
                      ├─ textDocument/references
                      ├─ textDocument/hover
                      ├─ textDocument/documentSymbol
                      └─ workspace/symbol
```

## 19.1 Pick a server per file

```python
LSP_SERVERS = {
    ".py":  ["pyright-langserver", "--stdio"],
    ".ts":  ["typescript-language-server", "--stdio"],
    ".tsx": ["typescript-language-server", "--stdio"],
    ".js":  ["typescript-language-server", "--stdio"],
    ".go":  ["gopls"],
    ".rs":  ["rust-analyzer"],
    ".c":   ["clangd"],
    ".cpp": ["clangd"],
}

class LspServerRegistry:
    SERVERS = LSP_SERVERS

    @classmethod
    def server_for(cls, path: str) -> list[str] | None:
        return cls.SERVERS.get(Path(path).suffix)
```

## 19.2 Wrap as a tool

```python
# pseudo-code; use `pylsp-jsonrpc` or a small custom client
class LspTools:
    """Thin wrapper around per-language LspClient instances."""

    def __init__(self, client_factory=LspClient.for_file):
        self._for_file = client_factory

    def definition(self, file: str, line: int, col: int) -> list[dict]:
        server = self._for_file(file)               # cached per language
        return server.request("textDocument/definition", {
            "textDocument": {"uri": f"file://{file}"},
            "position": {"line": line - 1, "character": col},
        })

    def references(self, file: str, line: int, col: int) -> list[dict]:
        server = self._for_file(file)
        return server.request("textDocument/references", {
            "textDocument": {"uri": f"file://{file}"},
            "position": {"line": line - 1, "character": col},
            "context": {"includeDeclaration": False},
        })

    def workspace_symbol(self, query: str, server) -> list[dict]:
        # search across the whole workspace by name
        return server.request("workspace/symbol", {"query": query})
```

Add to TOOLS (see [section 9.1](09-tool-calling.md)):

```python
{
  "name": "find_definition",
  "description": "Jump to the definition of a symbol at file:line:col.",
  "input_schema": {
    "type": "object",
    "properties": {"file": {"type": "string"},
                   "line": {"type": "integer"},
                   "col":  {"type": "integer"}},
    "required": ["file", "line", "col"],
  },
}
```

## 19.3 LSP vs AST vs RAG

```text
RAG       → "where is concept X discussed?"     fuzzy, embedding-based
AST       → "what's in this file?"              local, fast, one language
LSP       → "where else is THIS symbol used?"   semantic, cross-file, multi-lang
```

Use all three. They complement each other.

## 19.4 Pitfalls

```text
- LSP servers are stateful           → must send didOpen / didChange / didClose
                                       for every file you ask about
- 0-indexed positions                → LSP uses (line, character) starting at 0;
                                       most diff/git tools are 1-indexed
- Slow startup                       → cache one server per language; reuse
- Server crashes                      → restart on stderr/stdin EOF
- Multi-root workspaces               → some servers want a single rootUri;
                                       pick the closest ancestor
- Indexing time                       → rust-analyzer can take 30s+ on cold start;
                                       wait for "ready" notification before queries
```

## Coding steps (class-based reference implementation)

**Default = free / offline:** open-source language servers
(`pyright`, `gopls`, `rust-analyzer`, `typescript-language-server`)
over stdio JSON-RPC. Paid = none — all OSS.

LSP integration is **three cooperating classes** behind a single
`LspClient.definition(file, line, col)` entry point.

### Step 0 — config + constants

```python
@dataclass
class LspServerSpec:
    """Per-language server spec."""
    ext:          str
    command:      list[str]
    init_options: dict = field(default_factory=dict)

LSP_SERVERS = [
    LspServerSpec(ext=".py", command=["pyright-langserver", "--stdio"]),
    LspServerSpec(ext=".ts", command=["typescript-language-server", "--stdio"]),
    LspServerSpec(ext=".go", command=["gopls"]),
    LspServerSpec(ext=".rs", command=["rust-analyzer"]),
]
```

### Step 1 — `LspSession`

```python
class LspSession:
    """Manages one language-server process + open-doc lifecycle."""
    def __init__(self, spec: LspServerSpec, workdir: Path):
        self.spec, self.workdir, self.proc = spec, workdir, None
        self.docs_open: set[str] = set()
    async def initialize(self) -> None: ...                       # spawn + initialize
    async def definition(self, file: str, line: int, col: int) -> list[dict]: ...
    async def references(self, file: str, line: int, col: int) -> list[dict]: ...
    async def shutdown(self) -> None: ...
```

### Step 2 — `LspClient` (facade)

```python
class LspClient:
    """Entry point for go-to-def / find-refs; lazily spawns one
    `LspSession` per language extension on first use."""
    def __init__(self, workdir: str = ".",
                 specs: list[LspServerSpec] = LSP_SERVERS):
        self.workdir, self._specs = Path(workdir), specs
        self._sessions: dict[str, LspSession] = {}
    async def definition(self, file: str, line: int, col: int) -> list[dict]:
        sess = await self._session_for(Path(file).suffix)
        return await sess.definition(file, line, col) if sess else []
    async def references(self, file: str, line: int, col: int) -> list[dict]: ...
    async def _session_for(self, ext: str) -> LspSession | None: ...
```

### Step 3 — wire it up

```python
# inside CLI.__init__ (per README §Final composition)
self.lsp = LspClient(workdir=self._cfg.repo_root) \
    if self._cfg.lsp.enabled else None
# §3 AstQueryTool consults self.lsp when an editor is attached.
```

### Class-responsibility cheatsheet

| Class           | Owns                                | Swap when                       |
|-----------------|-------------------------------------|---------------------------------|
| `LspServerSpec` | One language's spawn command        | Add a new language              |
| `LspSession`    | One process + open-doc state        | Custom server flags / init opts |
| `LspClient`     | Per-language session pool + facade  | Multi-workspace setups          |

### Class diagram

```text
        ┌──────────────────┐
        │   LspClient        │  ── facade / entry point
        └─┬───────────────┘
          │ owns + lazy-spawns
          ▼
     ┌──────────────────┐      stdio JSON-RPC
     │ LspSession[]       │ ─────────────▶ pyright / gopls /
     │ (one per language) │                  rust-analyzer / tsserver
     └──────────────────┘

  Legend:  ◇── owns      ──▶ talks to
```

