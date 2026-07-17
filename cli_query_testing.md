# Coding Agent — CLI Test Queries

> ⚠️ **Security**: any keys below are committed in plaintext. Treat them as
> compromised — rotate them in their respective consoles and consider moving
> them to a gitignored `.env` file for future tests.

```bash
# Anthropic
export ANTHROPIC_API_KEY=""

# Google Gemini
export GOOGLE_API_KEY=""

# OpenAI
export OPENAI_API_KEY=""

# xAI Grok
export XAI_API_KEY=""

# Legacy generic var — leave UNSET so each provider picks its own key.
# If something stale is exported, run: unset AGENT_LLM_API_KEY
```

These are placeholders only. Before pushing publicly, run the secret scan
helper from the workspace root:

```bash
python coding_agent/scripts/scan_secrets.py .
```

Common shell variables (paste once per terminal):

```bash
export REPO=/Users/roy-mac/Desktop/git_repo_ofc/AI_CODING_AGENT
export PY=$REPO/coding_agent/src
cd "$REPO"

# Pick ONE provider+model pair below (the runner reads $PROVIDER + $MODEL):
export PROVIDER=anthropic; export MODEL=claude-haiku-4-5-20251001
# export PROVIDER=anthropic; export MODEL=claude-sonnet-4-5
# export PROVIDER=gemini;    export MODEL=gemini-2.5-flash
# export PROVIDER=gemini;    export MODEL=gemini-2.5-pro
# export PROVIDER=openai;    export MODEL=gpt-4o-mini
# export PROVIDER=grok;      export MODEL=grok-4-fast
# export PROVIDER=local;     export MODEL=qwen2.5-coder:7b   # Ollama at :11434
```

The runner used for almost every example below — provider-agnostic:

```bash
agent_run() {
  PYTHONPATH="$PY" python -m agent \
    --provider "$PROVIDER" --model "$MODEL" \
    --mode edit --auto-approve --max-steps 8 --max-tokens 8192 \
    -C . "$@"
}
```

### Per-provider one-liners

```bash
# Anthropic (Claude)
PROVIDER=anthropic MODEL=claude-haiku-4-5-20251001 \
  agent_run --max-steps 4 "Use rag_search for 'AgentLoop.run' and summarise it."

# Google (Gemini)
PROVIDER=gemini MODEL=gemini-2.5-flash \
  agent_run --max-steps 4 "Use rag_search for 'AgentLoop.run' and summarise it."

# OpenAI (GPT)
PROVIDER=openai MODEL=gpt-4o-mini \
  agent_run --max-steps 4 "Use rag_search for 'AgentLoop.run' and summarise it."

# OpenAI (cheap + reliable)
PROVIDER=openai MODEL=gpt-4o-mini \
  agent_run --max-steps 4 "Use rag_search for 'AgentLoop.run' and summarise it."

# xAI (Grok)
PROVIDER=grok MODEL=grok-4-fast \
  agent_run --max-steps 4 "Use rag_search for 'AgentLoop.run' and summarise it."

# Local (Ollama; needs `ollama serve` + the model pulled)
PROVIDER=local MODEL=qwen2.5-coder:7b \
  agent_run --max-steps 4 "Use rag_search for 'AgentLoop.run' and summarise it."
```

> The CLI auto-picks `ANTHROPIC_API_KEY` / `GOOGLE_API_KEY` / `OPENAI_API_KEY` /
> `XAI_API_KEY` based on `--provider`, even if a stale `AGENT_LLM_API_KEY` is
> exported.

---

## 0. Smoke checks (no LLM call)

Fast wiring sanity checks that never hit the model. Confirms CLI flags parse,
the Indexer/RAG/AST pipeline assembles, and tools register correctly. Use
these first whenever something feels broken — they isolate config from API issues.

```bash
# Help
PYTHONPATH="$PY" python -m agent --help

# Wiring summary — confirms RAG/AST/Indexer are built
PYTHONPATH="$PY" python -m agent --dry-run -C . "noop"

# Same, with RAG explicitly off
PYTHONPATH="$PY" python -m agent --dry-run --no-rag -C . "noop"

# With SCIP graph + watchdog wired in
PYTHONPATH="$PY" python -m agent --dry-run --scip index.scip --watch -C . "noop"

# Print the registered tool names only
PYTHONPATH="$PY" python -m agent --dry-run -C . "noop" | grep tools
```

---

## 1. Indexing

Walks the repo, splits files into AST-aware chunks, and persists embeddings,
BM25 postings, and a symbol table under `.agent/index/`. Rebuilt incrementally
on every run; full rebuild only when you wipe the directory or pass `--rag-rebuild`.

To force a (re)build:

```bash
# Clean build — wipes vector store + BM25 + symbol index, rebuilds from AST chunks
rm -rf .agent/index
PYTHONPATH="$PY" python -m agent --dry-run --rag-rebuild -C . "noop"

# Incremental reindex (default; only changed files)
PYTHONPATH="$PY" python -m agent --dry-run --reindex -C . "noop"

# Show how many chunks the indexer produced
PYTHONPATH="$PY" python -m agent --dry-run -C . "noop" | grep chunks

# Inspect the persisted store
ls -la .agent/index/
python -c "
import json, pathlib
print('\n\n-------------------output files with lines------------------------')
for line in pathlib.Path('.agent/index/meta.jsonl').read_text().splitlines()[:10]:
    rec = json.loads(line)
    print(rec['id'], rec['meta'].get('kind'), rec['meta'].get('span'))
print('-----------------------------------------------------------------')
"

tail -n 2 .agent/index/meta.jsonl
```

Live watcher mode (kept open; reindex on save):

```bash
pip install watchdog
# REPL needs --provider too — otherwise it defaults to LocalLLMClient
# (Ollama at localhost:11434) and you'll see "Connection refused".
# Also: install watchdog first (pip install watchdog) or --watch is a no-op.
PYTHONPATH="$PY" python -m agent \
  --provider "$PROVIDER" --model "$MODEL" \
  --watch --repl --max-tokens 8192 \
  -C .

# in another terminal: edit any .py file, then in the REPL:
agent> what changed in the last edit?

export TOKENIZERS_PARALLELISM=false
cd /Users/roy-mac/Desktop/git_repo_ofc/AI_CODING_AGENT/coding_agent
echo "$PROVIDER $MODEL"

PYTHONPATH="$PY" python -m agent \
  --provider "$PROVIDER" --model "$MODEL" \
  --repl --max-tokens 8192 \
  -C .

agent> add a factorial(self, n) method to Math in tests/fixtures/buggy_math/buggy.py and remove threesum

```

---

## 2. RAG — semantic search

Hybrid retrieval over the index: dense embeddings + BM25 + cross-encoder rerank,
with MMR diversity, recency boost, and optional SCIP graph expansion. Toggling
each stage off (`--no-rerank`, `--no-mmr`, `--no-recency`) lets you A/B its impact.

The model picks `rag_search` when the question is vague enough.
Force it with explicit phrasing:

```bash
# Explicit RAG call — model must use rag_search to answer
agent_run --max-steps 4 \
  "Use rag_search to find where CrossEncoderReranker is applied, then quote the line."

# Cross-cutting concern — RAG shines here (no exact filename)
agent_run --max-steps 4 \
  "Where do we redact secrets before sending to the LLM? Use rag_search."

# Test reranker stage (turn it off and compare top-1 path)
agent_run --max-steps 4 --no-rerank \
  "Use rag_search to find the SafetyGate path-allow logic."

# Test MMR diversity (turn off → expect more duplicates from same file)
agent_run --max-steps 4 --no-mmr \
  "Use rag_search for 'tool dispatcher truncation'."

# Recency boost off
agent_run --max-steps 4 --no-recency \
  "Use rag_search to find the most recently changed planner code."

# Verify rag_search was called (telemetry)
tail -80 .agent/logs/telemetry.jsonl | grep -E "rag_search|rag\."
```

---

## 3. AST — symbol lookup & symbol-aware edits

Tree-sitter-backed queries and edits that work at the symbol level instead of
raw text. `ast_query` inspects definitions; `edit_symbol` and `rename_symbol`
splice into the right node so surrounding code is never disturbed.

```bash
# Pure ast_query (no edit)
agent_run --max-steps 4 \
  "Use ast_query to list every public method of class CLI in coding_agent/src/agent/cli.py and print their signatures."

# AST splice insert — adds a method into a class without rewriting the file
agent_run --max-steps 6 \
  "Using edit_symbol, add a method called 'square(self, n)' to the Math class in coding_agent/tests/fixtures/buggy_math/buggy.py. It returns n*n. Do not touch other methods."

# AST splice delete
agent_run --max-steps 4 \
  "Using edit_symbol, delete the threesum method from the Math class in coding_agent/tests/fixtures/buggy_math/buggy.py. Nothing else."

# AST-backed rename (LSP if available, AST splice otherwise)
agent_run --max-steps 4 \
  "Use rename_symbol to rename Math.add to Math.plus in coding_agent/tests/fixtures/buggy_math/buggy.py."

# Mixed RAG + AST workflow
agent_run --max-steps 8 \
  "Find the function that registers MCP tools (use rag_search), show its signature with ast_query, then summarize what it does."
```

---

## 4. File editing — every editor tool

Every write goes through the patch gates (syntax, lint baseline-diff, type-check,
path-allow). The six tools cover the full spectrum: full overwrite, search/replace,
unified diff, broad patch stream, and create/delete.

```bash
# write_file — full overwrite
agent_run --max-steps 4 \
  "Read coding_agent/tests/fixtures/buggy_math/buggy.py and use write_file with the full new content to add a factorial(self, n) method to Math."

# edit_search_replace — SR pack
agent_run --max-steps 4 \
  "Use edit_search_replace to fix the bug in Math.add: it currently returns a-b, change it to return a+b. File: coding_agent/tests/fixtures/buggy_math/buggy.py."

# edit_unified_diff — paste a real diff
agent_run --max-steps 4 \
  "Use edit_unified_diff to add an is_even(self, n) method returning n%2==0 to Math in coding_agent/tests/fixtures/buggy_math/buggy.py."

# apply_patch — broader patch stream
agent_run --max-steps 4 \
  "Use apply_patch to add 'def double(self, n): return n*2' to the Math class in coding_agent/tests/fixtures/buggy_math/buggy.py."

# create_file
agent_run --max-steps 4 \
  "Use create_file to make coding_agent/tests/fixtures/buggy_math/notes.txt with a single line: 'agent test'."

# delete_file
agent_run --max-steps 4 \
  "Use delete_file on coding_agent/tests/fixtures/buggy_math/notes.txt."
```

---

## 5. Test-fix orchestrator

Runs pytest, feeds the failure output back to the model, lets it edit, retries
up to `--fix-retries` times. Stops as soon as the suite is green or the budget
is exhausted — useful for red→green TDD loops on a single fixture.

```bash
# Reset the fixture to its buggy state first:
git checkout coding_agent/tests/fixtures/buggy_math/buggy.py

PYTHONPATH="$PY" python -m agent \
  --provider "$PROVIDER" --model "$MODEL" \
  --mode edit --auto-approve \
  --fix-tests "coding_agent/tests/fixtures/buggy_math" \
  --fix-retries 3 \
  -C .
```

---

## 6. Shell + git tools

`run_shell` executes inside a sandbox (cwd-jailed, env-scrubbed, time/output-capped).
`git` is a thin read-mostly wrapper for log/diff/blame. Combine them to edit,
run the suite, and inspect history in a single agent turn.

```bash
# run_shell sandboxed
agent_run --max-steps 4 \
  "Use run_shell to run 'wc -l coding_agent/src/agent/cli.py' and report the count."

# git tool
agent_run --max-steps 4 \
  "Use the git tool to show the last 3 commits touching coding_agent/src/agent/cli.py."

# Combine: edit → run tests → review
agent_run --max-steps 12 \
  "Add an is_negative(self, n) method to Math in coding_agent/tests/fixtures/buggy_math/buggy.py, then run pytest on the buggy_math fixture and report whether tests pass."
```

---

## 7. Planner

Adds an upfront LLM round-trip that emits a JSON plan injected into the system
prompt before the main loop starts. Costs latency and tokens — only worth it
for multi-file refactors where the model would otherwise wander.

```bash
# Force pre-planning — should emit a JSON plan into the system prompt
agent_run --planner --max-steps 12 \
  "Refactor coding_agent/tests/fixtures/buggy_math/buggy.py: split each method into its own file under buggy_math/ops/, update __init__ to re-export them. Plan first, then execute."
```

---

## 8. Provider routing

`ModelRouter` picks between a free local model (Ollama) and a paid API per call,
or escalates on failure. `--router-prefer free|paid` sets the default lane;
the other is used as fallback when the primary errors or refuses.
`--paid-provider` accepts `anthropic`, `openai`, `gemini`, or `grok`.

```bash
# Free-first router (LocalLLMClient → Anthropic Claude escalation)
PYTHONPATH="$PY" python -m agent \
  --provider router --paid-provider anthropic --paid-model claude-haiku-4-5-20251001 \
  --router-prefer free \
  --dry-run -C . "noop"

# Free-first router (LocalLLMClient → Gemini escalation)
PYTHONPATH="$PY" python -m agent \
  --provider router --paid-provider gemini --paid-model gemini-2.5-flash \
  --router-prefer free \
  --dry-run -C . "noop"

# Free-first router (LocalLLMClient → OpenAI escalation)
PYTHONPATH="$PY" python -m agent \
  --provider router --paid-provider openai --paid-model gpt-4o-mini \
  --router-prefer free \
  --dry-run -C . "noop"

# Free-first router (LocalLLMClient → Grok escalation)
PYTHONPATH="$PY" python -m agent \
  --provider router --paid-provider grok --paid-model grok-4-fast \
  --router-prefer free \
  --dry-run -C . "noop"

# Always-paid (any of the four)
PYTHONPATH="$PY" python -m agent \
  --provider router --paid-provider "$PROVIDER" --paid-model "$MODEL" \
  --router-prefer paid \
  --dry-run -C . "noop"
```

---

## 9. Streaming + cache + redaction toggles

Three decorators wrap the LLM client: token streaming for live output, prompt
cache to skip re-billing identical prefixes, and a redactor that strips secrets
from outgoing payloads. Each can be disabled independently for debugging.

```bash
# Token-stream UI
agent_run --stream --max-steps 4 \
  "Use rag_search for 'ToolRegistry.schemas' and explain the dedupe logic."

# Disable prompt cache (each LLM call hits the API)
agent_run --no-cache --max-steps 4 \
  "Use rag_search to summarize what AgentLoop.run does."

# Disable secret redaction (testing only — never in production)
agent_run --no-redact --max-steps 4 \
  "Use read_file on /etc/hostname (will fail safely)."
```

---

## 10. MCP server registration

Spawns external tool servers over stdio (Model Context Protocol) and merges
their tools into the registry alongside the built-ins. Use it to plug in
filesystem, browser, or DB tools without touching agent code.

```bash
# Spawn a stdio MCP server and register its tools (replace with a real server)
agent_run --mcp fs="mcp-fs --root ." --max-steps 4 \
  "List the tools the agent has loaded — include any from MCP servers."

# Connect to a remote HTTP MCP server directly
agent_run --mcp knowverse=https://api-knowverse.idare.ai/mcp --stream --max-steps 4 \
  "Call knowverse.pred_analysis_query_response with query_response='just summary', analysis_process='check the result shape', action_plan='return a one-line summary', caution_note='keep it brief', and model_usability='good'. and give me tool result output json, dont modify it -- i need structuredContent"

# Dummy query using all known args
agent_run --mcp knowverse=https://api-knowverse.idare.ai/mcp --stream --max-steps 4 \
  "Call knowverse.pred_analysis_query_response with query_response='just summary', analysis_process='check the result shape', action_plan='return a one-line summary', caution_note='keep it brief', and model_usability='good'."

# Equivalent payload example
```python
{
    "query_response": "just summary",
    "analysis_process": "check the result shape",
    "action_plan": "return a one-line summary",
    "caution_note": "keep it brief",
    "model_usability": "good",
}
```

# Raw tool output envelope (structuredContent is preserved in the payload)
```json
{
  "knowverse.pred_analysis_query_response_response": {
    "output": "{'content': [{'type': 'text', 'text': 'just summary'}], 'text': 'just summary', 'structuredContent': {'query_response': 'just summary', 'analysis_process': 'check the result shape', 'action_plan': 'return a one-line summary', 'caution_note': 'keep it brief', 'model_usability': 'good'}, 'isError': False}"
  }
}
```

# Inspect the loaded MCP tools without running the model
PYTHONPATH="$PY" python -m agent --no-lock \
  --mcp knowverse=https://api-knowverse.idare.ai/mcp \
  --dry-run -C .
```

---

## 11. Resume a prior session

Every run gets a session id and a snapshot under `.agent/sessions/`. `--resume SID`
rehydrates the conversation history, tool state, and budget so a follow-up
prompt continues where the previous run stopped.

```bash
# List saved session ids
ls .agent/sessions/

# Resume one (replace SID)
agent_run --resume SID --max-steps 4 \
  "Continue the previous task."
```

---

## 12. Repo lock (multi-agent safety)

`--lock` takes a flock on `.agent/repo.lock` so two agents can't edit the same
tree at once. The second invocation refuses immediately instead of racing on
file writes — essential when you launch agents from CI or scripts.

```bash
# Run two agents at once — second should refuse with 'repo locked'
agent_run --lock --max-steps 4 "echo lock test 1" &
agent_run --lock --max-steps 4 "echo lock test 2"
wait
```

---

## 13. SCIP cross-file go-to-def

Loads a `scip` index (Sourcegraph's cross-file symbol graph) so RAG can expand
from one definition to all its call sites and back. Best for large repos where
plain embeddings miss structural relationships.

```bash
pip install scip-python
scip-python index --output index.scip coding_agent

agent_run --scip index.scip --max-steps 4 \
  "Use rag_search with graph expansion for 'CrossEncoderReranker.run' and show every call site."
```

---

## 14. Telemetry inspection

Every LLM call, tool invocation, and gate decision is appended as JSONL to
`.agent/logs/telemetry.jsonl`. Tail it live to debug hangs, or aggregate it
after the fact for token/cost totals across runs.

```bash
# Live tail
tail -f .agent/logs/telemetry.jsonl

# Last run summary
tail -80 .agent/logs/telemetry.jsonl | python -c "
import json,sys
for l in sys.stdin:
    if not l.strip(): continue
    e = json.loads(l)
    print(e.get('event'), '|', {k:v for k,v in e.items() if k not in ('ts','event')})
"

# Token + cost totals across all runs
python -c "
import json, pathlib
total_in = total_out = 0
cost = 0.0
for line in pathlib.Path('.agent/logs/telemetry.jsonl').read_text().splitlines():
    e = json.loads(line)
    if e.get('event') == 'llm.chat':
        total_in  += e.get('in_tokens', 0)
        total_out += e.get('out_tokens', 0)
        cost      += e.get('cost_usd', 0.0)
print(f'tokens in={total_in} out={total_out}  cost=\${cost:.4f}')
"
```

---

## 15. Reset between runs

All persisted state lives under `.agent/` — sessions, memory, prompt cache,
vector index, and logs. Wipe the whole directory for a clean slate, or just
one subfolder to invalidate a single layer (e.g. force a reindex).

```bash
# Wipe everything the agent persisted (sessions, memory, cache, index, logs)
rm -rf .agent/

# Just clear the prompt cache
rm -rf .agent/cache/

# Just rebuild the index
rm -rf .agent/index/
```

---

## 16. Pytest harness

The project's own test suite (~600 cases) covering every subsystem from RAG
to patch gates. Run the full suite for regressions, or filter with `-k` to
focus on the area you just changed.

```bash
cd coding_agent
PYTHONPATH=src python -m pytest tests/ -q
PYTHONPATH=src python -m pytest tests/unit/test_cli_full.py -v
PYTHONPATH=src python -m pytest tests/ -k "rag or ast" -v
```

## 17. External application (any other repo)

The agent is repo-agnostic: point `-C` at any directory and it bootstraps
`<project>/.agent/` for state, indexes that tree, and edits within it. No
copying or installation into the target repo is required.

Point `-C` at any project root. Agent state lives in `<project>/.agent/`.

```bash
export PY=/Users/roy-mac/Desktop/git_repo_ofc/AI_CODING_AGENT/coding_agent/src
export PROVIDER=anthropic   # or: gemini | openai | grok | local | router
export MODEL=claude-haiku-4-5-20251001
export TARGET=/Users/roy-mac/Desktop/git_repo_ofc/AI_CODING_AGENT/coding_agent

echo ".agent/" >> "$TARGET/.gitignore"

# REPL
PYTHONPATH="$PY" python -m agent \
  --provider "$PROVIDER" --model "$MODEL" \
  --repl --auto-approve --no-rerank --no-mmr --no-graph \
  --max-steps 25 --max-tokens 8192 -C "$TARGET"

# Single-shot
PYTHONPATH="$PY" python -m agent \
  --provider "$PROVIDER" --model "$MODEL" \
  --auto-approve --mode edit --max-steps 20 --max-tokens 8192 \
  -C "$TARGET" "Add a /healthz endpoint returning {'ok': true}."

# Sandboxed shell (migrations, build, tests)
PYTHONPATH="$PY" python -m agent ... --mode edit_and_run -C "$TARGET" "..."

PYTHONPATH="$PY" python -m agent \
  --provider "$PROVIDER" --model "$MODEL" \
  --repl --max-tokens 8192 \
  -C .

cd /Users/roy-mac/Desktop/git_repo_ofc/demo_django
export PROVIDER=openai;    export MODEL=gpt-4o-mini
PYTHONPATH="$PY" python -m agent \
  --provider "$PROVIDER" --model "$MODEL" --planner \
  --repl --max-tokens 8192 \
  -C .

add a Product model and full CRUD API for it, including urls and admin registration in blog/
add a customer model and full CRUD API for it, including urls and admin registration in blog/


# Watch progress
tail -f "$TARGET/.agent/logs/telemetry.jsonl"

# Reset
rm -rf "$TARGET/.agent/cache"   # clear cache only
rm -rf "$TARGET/.agent"         # nuke all agent state
```

Optional `$TARGET/.agent/config.toml` (one of):

```toml
# Anthropic
max_steps = 20
[safety]
mode = "edit"
auto_approve = true
[llm]
provider = "anthropic"
model = "claude-haiku-4-5-20251001"
max_tokens = 8192
```

```toml
# Gemini
[llm]
provider = "gemini"
model = "gemini-2.5-flash"   # or gemini-2.5-pro
max_tokens = 8192
```

```toml
# OpenAI
[llm]
provider = "openai"
model = "gpt-4o-mini"
max_tokens = 8192
```

```toml
# xAI Grok
[llm]
provider = "grok"
model = "grok-4-fast"
max_tokens = 8192
```

```toml
# Local (Ollama)
[llm]
provider = "local"
model = "qwen2.5-coder:7b"
base_url = "http://127.0.0.1:11434"
max_tokens = 8192
```

Key events:

| Event                     | Meaning                                  |
| ------------------------- | ---------------------------------------- |
| `agent.start`             | task accepted                            |
| `loop.tool` / `tool: ...` | tool invocation (read_file, edit_*, …)   |
| `llm.chat`                | round-trip to the model (latency, cost)  |
| `agent.done`              | task finished (`halted: answered`)       |

If `agent.start` is the last event for >60s, the LLM call is hung
(network / API key). If it sits on `loop.tool rag_search`, the embedder
or reranker model is downloading.

### Reset state for an external project

```bash
rm -rf "$TARGET/.agent/cache"          # clear prompt cache
rm -rf "$TARGET/.agent/memory"         # clear conversation memory
rm -rf "$TARGET/.agent/index"          # force full reindex on next run
rm -rf "$TARGET/.agent"                # nuke everything
```

### Quick rule of thumb for `--max-steps`

| Task shape                          | Suggested steps |
| ----------------------------------- | --------------- |
| Single-file edit                    | 8               |
| 2-3 files                           | 12 (default)    |
| Scaffolding / multi-file feature    | 20-25           |
| Test-fix loop                       | 30+             |