# coding_agent

Implementation of the [plan](../plan/README.md). This is the
**walking skeleton** — Stage A is real, Stages B–E are class skeletons
that raise `NotImplementedError`.

## Quick start

```bash
cd coding_agent
pip install -e .
agent --help
agent "list all .py files"          # uses LocalLLMClient → needs Ollama running locally
```

## Layout

Mirrors [README §World-class folder structure](../plan/README.md#world-class-folder-structure)
1-to-1.

## Stage A status (working)

- `CLI` (`cli.py`) — composition root
- `AgentLoop` (`core/loop.py`) — bounded tool-call loop
- `Tool` ABC + `ToolRegistry` (`tools/`)
- `ReadFileTool`, `SearchTool`, `WriteFileTool`, `RunShellTool`
- `PatchApplier`, `StashRevert` (`patch/`)
- `Sandbox` ABC + `LocalSandbox` (`sandbox/`)
- `SafetyGate` (`safety/`)
- `LLMClient` ABC + `LocalLLMClient` (Ollama) (`llm/`)

Everything else is an importable skeleton; see the per-component plan
files for the contract each class must satisfy when filled in.
