# AI Power Coding Agent

AI Power Coding Agent is a Cursor-style AI developer assistant built for terminal and repo-native workflows. It can plan work, inspect code, edit files, run tests, use tools, and iterate on changes inside the target workspace.

The project is designed for practical software engineering tasks:

- Code understanding and navigation
- Plan-driven multi-step changes
- Safe file editing and patch application
- Unit test execution and test-fix loops
- CLI-based interactive usage
- Streaming output when supported by the selected model
- MCP tool integration for local and remote external tools

## What It Can Do

- Read files, search code, and inspect symbols
- Apply edits through guarded patch and replacement tools
- Run shell commands in a sandboxed environment
- Execute test-fix workflows against pytest targets
- Use RAG / SCIP-backed retrieval for large codebases
- Resume sessions and keep conversation memory across runs
- Connect to MCP servers, including local stdio servers and remote HTTP MCP endpoints
- Stream responses incrementally when `--stream` is enabled

## Core Workflows

### Planning

The agent can decompose a task into steps before executing changes. This is useful for multi-file refactors, feature additions, and code migrations.

### Coding

The agent can edit existing code or create new files while keeping changes small and scoped. It is intended to behave like a coding companion rather than a general chatbot.

### Testing

The repository includes unit tests for the agent itself, plus an orchestration flow that can run tests, inspect failures, and attempt fixes.

### User Testing via CLI

The CLI supports direct one-shot prompts, REPL mode, fix-test loops, dry-runs, provider selection, MCP wiring, and streaming output.

## Repository Layout

Key paths inside the coding agent:

- `src/agent/` - main application code
- `src/agent/core/` - loop, planning, prompt, and retrieval orchestration
- `src/agent/llm/` - provider clients, streaming, cache, resilience, and redaction
- `src/agent/tools/` - read, write, edit, shell, git, AST, and RAG tools
- `src/agent/integrations/mcp/` - MCP client, registry, adapter, and local server
- `tests/unit/` - unit coverage for CLI, tools, streaming, MCP, and loop behavior
- `cli_query_testing.md` - CLI examples and usage recipes

## Quick Start

### Install

From the coding agent directory:

```bash
cd coding_agent
python -m pip install -r requirements.txt
```

### Run the CLI

```bash
PYTHONPATH=src python -m agent --help
```

### Dry Run

Dry-run builds the agent wiring without calling the model:

```bash
PYTHONPATH=src python -m agent --dry-run -C . "noop"
```

## Common Usage

### One-shot task

```bash
PYTHONPATH=src python -m agent -C . "Add a new utility function and update the related tests."
```

### REPL mode

```bash
PYTHONPATH=src python -m agent --repl -C .
```

### Test-fix loop

```bash
PYTHONPATH=src python -m agent --fix-tests "tests/unit" -C .
```

### Streaming output

```bash
PYTHONPATH=src python -m agent --stream -C . "Reply with exactly: ok"
```

### MCP server integration

```bash
PYTHONPATH=src python -m agent \
	--mcp knowverse=https://api-knowverse.idare.ai/mcp \
	-C . "Call knowverse.pred_analysis_query_response with the required arguments."
```

## Testing

Run the agent test suite:

```bash
cd coding_agent
PYTHONPATH=src python -m pytest tests/ -q
```

Useful targeted checks:

```bash
PYTHONPATH=src python -m pytest tests/unit/test_cli_full.py -q
PYTHONPATH=src python -m pytest tests/unit/test_streaming_step13.py -q
PYTHONPATH=src python -m pytest tests/unit/test_mcp_step18.py -q
PYTHONPATH=src python -m pytest tests/unit/test_step09_12_rewire.py -q
```

## Configuration

The agent supports provider and model selection through CLI flags and environment variables. Common providers include:

- `local`
- `anthropic`
- `openai`
- `gemini`
- `grok`
- `router`

Example:

```bash
export GOOGLE_API_KEY="..."
PYTHONPATH=src python -m agent --provider gemini --model gemini-2.5-flash -C . "Reply with exactly: ok"
```

## MCP Support

The agent can load external MCP servers and merge their tools into the local registry.

- Local stdio servers are supported with `--mcp NAME=CMD`
- Remote HTTP MCP endpoints are supported directly
- A built-in local MCP server is available with `--mcp-local`

Example:

```bash
PYTHONPATH=src python -m agent \
	--mcp knowverse=https://api-knowverse.idare.ai/mcp \
	--stream -C . \
	"Call knowverse.pred_analysis_query_response with the required arguments."
```

## Streaming Behavior

Streaming is available when the selected provider and runtime path support it. The CLI flag `--stream` enables incremental token output, which is useful for long responses and interactive user feedback.

Note:

- Streaming is token/chunk based, not guaranteed word-by-word
- Some providers or wrappers may fall back to non-streaming behavior
- The agent will still complete the task even if streaming is unavailable

## Safety and Guardrails

- File edits go through guarded tools and approval gates
- Shell execution is sandboxed
- Secret redaction can be enabled in the LLM wrapper stack
- Repo locking is available to reduce concurrent write conflicts
- Session and telemetry data are stored under `.agent/`
- Before pushing public changes, run `python coding_agent/scripts/scan_secrets.py .` to catch literal keys or tokens

## Development Notes

- The agent is composed in `coding_agent/src/agent/cli.py`
- The bounded tool loop lives in `coding_agent/src/agent/core/loop.py`
- The primary LLM wrappers live in `coding_agent/src/agent/llm/`
- MCP integration lives in `coding_agent/src/agent/integrations/mcp/`

If you want to add a new capability, start by locating the owning tool or wrapper, then add focused unit tests before wiring it into the CLI.

## Example Targets

This agent is especially useful for:

- Feature development across multiple files
- Test-driven bug fixing
- CLI and automation workflows
- Large-repo code exploration
- Tool-assisted refactoring
- External tool integration through MCP

## License


