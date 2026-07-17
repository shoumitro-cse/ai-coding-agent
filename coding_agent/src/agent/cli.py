"""
cli.py — `CLI`. Composition root.

Run-time state diagram (ASCII):

    [ python -m agent / agent ... ]
                 |
                 v
    +-------------------------+
    |  CLI.main(argv)         |
    |  CLI(argv).run()        |
    +-----------+-------------+
                |
                v
    +-------------------------+      ConfigLoader → AgentConfig
    |  _load_config           |      reads <repo>/.agent/config.toml
    |  _apply_overrides       |      CLI flags win over file values
    +-----------+-------------+
                |
                v
    +-------------------------+      builds object graph in this order:
    |  _build → _build_inner  |        safety → sandbox → patch
    |                         |        → telemetry → sessions → memory
    |                         |        → (optional) lock
    |                         |        → llm: base [→ ModelRouter]
    |                         |               → StreamingLLM → TracingLLM
    |                         |               → RedactingLLM → PromptCache
    |                         |               → ResilientLLM
    |                         |        → tools (read/edit/run/git/ast …)
    |                         |        → RAG (default ON; +RagSearchTool)
    |                         |        → MCP servers (--mcp / --mcp-local)
    |                         |        → planner (--planner)
    |                         |        → AgentLoop
    +-----------+-------------+
                |
                v
    +-------------------------+   yes
    | dry_run? ───────────────|──────► _print_wiring → exit 0
    +-----------+-------------+
                | no
                v
    +-------------------------+   yes
    | --fix-tests? ───────────|──────► TestFixOrchestrator
    +-----------+-------------+        (pytest → fix → retry)
                | no
                v
    +-------------------------+   yes   +----------------------+
    | --repl? ────────────────|───────► |  REPL: each line     |
    +-----------+-------------+         |  → _run_once(task)   |
                | no                    +----------+-----------+
                v                                  |
    +-------------------------+                    |
    |  _run_once(task)        |◄───────────────────+
    +-----------+-------------+
                |
                v
    +-------------------------+      _frame_task: STRICT SCOPE preface
    |  loop.run(task)         |      AgentLoop = bounded ReAct:
    |   ┌─────────────────┐   |        1) ask LLM with msgs + tool schemas
    |   │ ask LLM → tools │◄──┤        2) dispatch tool_calls via registry
    |   │ append results  │   |        3) repeat until answered, no_progress,
    |   └────────┬────────┘   |           or max_steps
    +------------|------------+
                 v
    +-------------------------+      writes go through SafetyGate +
    |  result: final / steps  |      PatchApplier; LLM I/O is logged
    |  / tool_log / halted    |      to .agent/logs/telemetry.jsonl
    +-----------+-------------+
                |
                v
    +-------------------------+      stop watcher, close MCP servers,
    |  _shutdown(ctx)         |      release repo lock
    +-----------+-------------+
                |
                v
              [ exit ]

Key flags worth knowing:
  --provider / --model       pick the LLM (local|anthropic|openai|gemini|grok|router)
  --mode read_only|edit|edit_and_run   what the agent is allowed to do
  --auto-approve             skip the y/n prompt before each write
  --max-steps / --max-tokens budget caps
  --planner / --no-planner   upfront planning pass (on by default)
  --rag / --no-rag / --reindex / --rag-rebuild / --watch / --scip
                             RAG controls (SCIP defaults to index.scip)
  --no-rerank / --no-mmr / --no-graph / --no-recency
                             toggle individual RAG stages
  --stream                   token-level streaming UI when supported
  --no-cache / --no-redact   disable prompt cache / secret redaction
  --mcp NAME='CMD'           register an external MCP tool server
    --mcp-local                register the built-in local MCP tool server
  --lock / --no-lock         repo mutex lock (default ON); --no-lock to skip
  --resume / --no-resume     auto-resume most recent session (default ON);
                             use --no-resume to start fresh

State lives under `<repo>/.agent/` (sessions, memory, cache, index, logs).
See `cli_query_testing.md` for end-to-end examples.

Resume data-flow:
    --resume (default ON) loads the most recent session from SessionStore
    and replays its user/assistant messages into ConversationMemory.

    SessionStore.list_sessions()  →  pick most recent by 'created' timestamp
            |
            v
    SessionStore.load_messages(sid)  →  [{"role":"user","content":"..."},
                                         {"role":"assistant","content":"..."}]
            |
            v
    for msg in prior:
        memory.append(Message(role, content))
            |
            v
    AgentLoop._pack() calls memory.recent()
            |
            v
    ContextBudget.pack(system, history, memory=recalled)
            |
            v
    llm.chat(msgs, tools)  →  LLM sees full prior conversation

    Without --resume (or --no-resume):
        memory is empty → LLM has zero context from prior runs.

Memory vs Sessions — why both?
    ConversationMemory (conversation.jsonl)
        Stores message content (role + text) for LLM context recall.
        Used by _pack() to feed prior turns into the LLM prompt.
        Think: "what the LLM remembers".

    SessionStore (sessions.sqlite)
        Stores structured events (start, tool calls, plan, done, errors)
        grouped by session ID with timestamps, status, repo path.
        Think: "an audit log of what happened".

    Example:
        Memory:   [user: "add discount field"] [assistant: "Done, added..."]
        Session:  {event: "start", task: "add discount field", sid: "d251..."}
                  {event: "tool", step: 1, tool: "read_file", ok: true}
                  {event: "tool", step: 2, tool: "edit_search_replace", ok: true}
                  {event: "done", halted: "answered", steps: 2}

    Memory doesn't track which run a message belongs to, tool call
    metadata, step numbers, success/failure, or timing.  Sessions do.
    Sessions don't store the actual message content the LLM needs
    for context recall.  Different access patterns, different stores.

State directory quick reference (`<repo>/.agent/`):
    audit.jsonl
        Append-only JSON Lines audit trail of key agent actions and outcomes.

    backups/
        Safety backups created by patch/write tools before mutating files.

    config.toml
        Agent runtime configuration (provider/model/safety/index settings).

    logs/
        Runtime logs (for example telemetry JSONL event streams).
    logs/telemetry.jsonl
        JSON Lines telemetry sink for structured run events and metrics.

    memory/
        Conversation memory storage used across runs (history/notes/facts).
    memory/conversation.jsonl
        JSON Lines conversation history used to restore context between runs.

    index/
        Persisted local code index artifacts used by RAG/search components.
    index/meta.jsonl
        JSON Lines metadata for vector/index state (schema/version/chunk stats).
    index/vectors.npz
        NumPy compressed array file containing persisted embedding vectors.

    cache/
        Prompt/response cache data used to avoid repeated LLM calls.
    qcache.sqlite
        SQLite database for query cache entries.
    qcache.sqlite-wal
        WAL = Write-Ahead Logging (or Write-Ahead Log) sidecar for qcache writes.
    qcache.sqlite-shm
        SHM = Shared Memory sidecar used with WAL for index/lock coordination.

    qembed.sqlite
        SQLite database for query embedding cache vectors/metadata.
    qembed.sqlite-wal
        WAL sidecar for qembed (Write-Ahead Logging).
    qembed.sqlite-shm
        SHM sidecar for qembed (Shared Memory coordination for WAL mode).

    sessions/
        Session persistence directory for run/session metadata.
    sessions/sessions.sqlite
        SQLite database for session metadata and message history.
    sessions/sessions.sqlite-wal
        WAL sidecar for sessions (Write-Ahead Logging / Write-Ahead Log).
    sessions/sessions.sqlite-shm
        SHM sidecar for sessions (Shared Memory coordination for WAL mode).

Collaborators built and injected by `_build` / `_build_inner`
(everything `CLI` constructs to assemble the agent; "opt" = only built
when the matching flag/config is set, otherwise None):

  Config & paths
    cfg            AgentConfig          loaded from <repo>/.agent/config.toml
    repo_root      Path                 resolved from -C / --cwd
    state_dir      Path                 <repo>/.agent (auto-created)
    backup_dir     Path                 state_dir/backups
    log_path       Path                 state_dir/logs/telemetry.jsonl

  Safety
    ignore         IgnoreMatcher        from .agentignore (empty if missing)
    policy         PermissionPolicy     mode = read_only|edit|edit_and_run
    gate           SafetyGate           guards every write/shell call
    approver       CliApprover          DiffViewer + auto_approve flag

  Sandbox
    sb_pol         SandboxPolicy        cpu/mem/timeout/network from cfg
    sandbox        LocalSandbox |       DockerSandbox if cfg.sandbox.kind
                   DockerSandbox        =="docker" and docker available,
                                        else LocalSandbox fallback

  Patch / edit plumbing
    applier        PatchApplier         repo_root + backup_dir

  Telemetry & persistence
    telemetry      TelemetryLogger      JSONL sink at log_path
    sessions       SessionStore         state_dir/sessions
    memory         ConversationMemory   state_dir/memory/conversation.jsonl
    budget         ContextBudget        default-constructed window packer
    lock           RepoLock | None      only with --lock; acquires repo.lock

  LLM stack (decorator chain, innermost → outermost)
    base           LocalLLMClient |     picked by --provider
                   AnthropicClient |
                   OpenAIClient |
                   GeminiClient |
                   GrokClient |
                   ModelRouter         (router wraps free + opt paid client)
    [opt]          StreamingLLM        only with --stream
    llm            TracingLLM(base, telemetry, CostCalculator)
                   → RedactingLLM      unless --no-redact
                   → PromptCache       unless --no-cache (state_dir/cache)
                   → ResilientLLM      retry wrapper (max_retries=2)

  Tools (always-on)
    ReadFileTool, SearchTool, WriteFileTool, ApplyPatchTool,
    EditSearchReplaceTool, EditUnifiedDiffTool, EditSymbolTool,
    RenameSymbolTool, CreateFileTool, DeleteFileTool,
    RunShellTool, GitOpsTool, AstQueryTool

  RAG (default ON; disabled by --no-rag)
    embedder       LocalEmbedder        cfg.index.embedder
    store          NumpyCosineStore     cfg.index.store, persisted on disk
    bm25           FastembedBM25Index | cfg.index.bm25
                   RankBM25Index
    indexer        Indexer              chunker=AstChunker, +ignore
    scip_graph     ScipGraph | None     only with --scip PATH
    rcfg           RagConfig            stage toggles from --no-rerank /
                                        --no-mmr / --no-graph / --no-recency
    pipeline       RagPipeline          embedder+store+bm25+rcfg+scip+llm
    rag_tool       RagSearchTool        appended to tools
    watcher        IndexWatcher | None  only with --watch (needs watchdog)

  MCP (opt-in via --mcp NAME=CMD, repeatable)
    mcp_registry   McpRegistry | None
    mcp_tools      list[Tool]           discovered adapters appended to tools

  Registry & prompt
    registry       ToolRegistry         wraps the final tools list
        sys_prompt     str                  rendered from src/agent/prompts/system.md
                                                                                (fallback: prompts/system.md)

  Planner (opt-in via --planner)
        planner        Planner | None       prompt from src/agent/prompts/planner.md
                                                                                (fallback: prompts/planner.md)
                                        (falls back to inline default)

  Loop
    loop           AgentLoop            llm + registry + sys_prompt
                                        + max_steps, max_tokens, temperature
                                        + memory, budget, planner,
                                          sessions, approver, telemetry

All of the above are returned in the `ctx` dict consumed by `_run_once`,
`_run_repl`, `_run_fix_tests`, `_print_wiring`, and `_shutdown`.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from agent.config import AgentConfig, ConfigLoader
from agent.core.budget import ContextBudget
from agent.core.loop import AgentLoop
from agent.core.planner import Planner
from agent.core.prompt import SystemPrompt
from agent.core.rag_pipeline import RagPipeline
from agent.core.test_fix import TestFixOrchestrator
from agent.index.bm25 import BM25Index
from agent.index.bm25_fastembed import FastembedBM25Index
from agent.index.bm25_rank import RankBM25Index
from agent.index.chunker import AstChunker
from agent.index.embedder import Embedder
from agent.index.embedder_local import LocalEmbedder
from agent.index.reindex import Indexer
from agent.index.scip import ScipGraph
from agent.index.store import VectorStore
from agent.index.store_numpy import NumpyCosineStore
from agent.index.watcher import IndexWatcher
from agent.llm.base import LLMClient
from agent.llm.cache import PromptCache
from agent.llm.local_client import LocalLLMClient
from agent.llm.anthropic_client import AnthropicClient
from agent.llm.gemini_client import GeminiClient
from agent.llm.grok_client import GrokClient
from agent.llm.openai_client import OpenAIClient
from agent.llm.redact import Redactor
from agent.llm.redacting_llm import RedactingLLM
from agent.llm.resilient import ResilientLLM
from agent.llm.routing import ModelRouter
from agent.llm.streaming import StreamingLLM
from agent.memory.conversation import ConversationMemory
from agent.memory.lock import RepoLock
from agent.memory.session import SessionStore
from agent.patch.apply import PatchApplier
from agent.review.approver_cli import CliApprover
from agent.review.diff_view import DiffViewer
from agent.safety.gate import SafetyGate
from agent.safety.ignore import IgnoreMatcher
from agent.safety.permissions import Mode, PermissionPolicy
from agent.sandbox.base import Sandbox
from agent.sandbox.docker import DockerSandbox
from agent.sandbox.local import LocalSandbox
from agent.sandbox.policy import SandboxPolicy
from agent.telemetry.cost import CostCalculator
from agent.telemetry.logger import TelemetryLogger
from agent.telemetry.tracer import TracingLLM
from agent.tools.base import Tool
from agent.tools.git_ops import GitOpsTool
from agent.tools.ast_query import AstQueryTool
from agent.tools.apply_patch import ApplyPatchTool
from agent.tools.edit_tools import (
    CreateFileTool,
    DeleteFileTool,
    EditSearchReplaceTool,
    EditSymbolTool,
    EditUnifiedDiffTool,
    RenameSymbolTool,
)
from agent.tools.rag_search import RagSearchTool
from agent.tools.read_file import ReadFileTool
from agent.tools.registry import ToolRegistry
from agent.tools.run_shell import RunShellTool
from agent.tools.search import SearchTool
from agent.tools.write_file import WriteFileTool
from agent.integrations.mcp.registry import McpRegistry, McpServerConfig


_TASK_PREFACE = (
    "STRICT SCOPE — obey literally:\n"
    "- Do EXACTLY what I ask. Nothing more.\n"
    "- If I ask for one function, add ONE function. No variants, no helpers,\n"
    "  no tests, no docstrings, no type hints, no comments, no examples.\n"
    "- Do NOT refactor, rename, or 'improve' surrounding code.\n"
    "- Make the smallest possible diff. Stop as soon as the request is met.\n"
    "- If `rag_search` already returned the snippet you need, quote it from\n"
    "  `results[*].text` directly — do NOT call `read_file` on the same path.\n"
    "- If the task names an MCP tool, call that tool directly. Never try to\n"
    "  import it as a Python module or use `run_shell` to fake the tool call.\n"
    "- Final reply: 1-3 short sentences. No bullet lists, no emojis.\n\n"
    "TASK:\n"
)


class CLI:
    """Single composition root: parses argv, builds the object graph, runs."""

    def __init__(self, argv: list[str]) -> None:
        self._argv = argv
        self._args = self._parse(argv)

    @classmethod
    def main(cls, argv: list[str] | None = None) -> int:
        """Console-script entry point. Mirrors ``python -m agent``."""
        return cls(list(sys.argv[1:] if argv is None else argv)).run()

    @staticmethod
    def _frame_task(task: str) -> str:
        return _TASK_PREFACE + task

    # ---------- argv ----------
    @staticmethod
    def _parse(argv: list[str]) -> argparse.Namespace:
        p = argparse.ArgumentParser(prog="agent", description="Cursor-like coding agent (walking skeleton).")
        p.add_argument("task", nargs="*", help="Natural-language task; if absent, runs interactively.")
        p.add_argument("-C", "--cwd", default=".", help="Repository root.")
        p.add_argument("--mode", choices=["read_only", "edit", "edit_and_run"], default=None, help="Permission mode (default: edit_and_run).")
        p.add_argument("--provider", choices=["local", "anthropic", "openai", "gemini", "grok", "router"], default=None)
        p.add_argument("--model", default=None, help="Override LLM model (e.g. claude-3-5-sonnet-latest)")
        p.add_argument("--paid-provider", choices=["anthropic", "openai", "gemini", "grok"], default=None, help="For --provider router: which paid backend to escalate to.")
        p.add_argument("--paid-model", default=None, help="Model for the paid backend in --provider router.")
        p.add_argument("--router-prefer", choices=["free", "paid", "auto"], default="auto", help="Routing policy when --provider router is used.")
        p.add_argument("--stream", action="store_true", help="Wrap the LLM stack with StreamingLLM (token-level UI when supported).")
        p.add_argument("--planner", action=argparse.BooleanOptionalAction, default=True, help="Run Planner.make_plan(task) before the loop and inject the plan into the system prompt. Enabled by default; use --no-planner to skip.")
        p.add_argument("--mcp", action="append", default=[], metavar="NAME=CMD", help="Register an external MCP server (repeatable). Example: --mcp fs='mcp-fs --root .'")
        p.add_argument("--mcp-local", action="store_true", help="Register the built-in local MCP server.")
        p.add_argument("--max-steps", type=int, default=None)
        p.add_argument("--max-tokens", type=int, default=None, help="Override per-call LLM max output tokens (default from config: 16384).")
        p.add_argument("--auto-approve", action="store_true")
        p.add_argument("--no-cache", action="store_true", help="Disable prompt cache.")
        p.add_argument("--no-redact", action="store_true", help="Disable secret redaction (testing only).")
        p.add_argument("--repl", action="store_true", help="Interactive REPL mode.")
        p.add_argument("--fix-tests", metavar="PYTEST_ARGS", default=None, help="Run TestFixOrchestrator: pytest \u2192 fix \u2192 retry. Pass pytest args, e.g. --fix-tests='tests/foo'")
        p.add_argument("--fix-retries", type=int, default=3)
        p.add_argument("--rag", action="store_true", help="(default ON) Enable RAG: build CodeIndexer + RagPipeline + RagSearchTool.")
        p.add_argument("--no-rag", action="store_true", help="Disable RAG entirely (no indexing, no rag_search tool).")
        p.add_argument("--reindex", action="store_true", help="Force re-index on startup (implies --rag).")
        p.add_argument("--watch", action="store_true", help="Start the watchdog file watcher; debounced reindex on save (implies --rag).")
        p.add_argument("--scip", nargs="?", const="index.scip", default="index.scip", metavar="PATH", help="Load a SCIP code-graph file for cross-file go-to-def (default: index.scip).")
        p.add_argument("--no-rerank", action="store_true", help="Disable cross-encoder reranker in the RAG pipeline.")
        p.add_argument("--no-mmr", action="store_true", help="Disable MMR diversification in the RAG pipeline.")
        p.add_argument("--no-graph", action="store_true", help="Disable graph expansion (symbol/SCIP) in the RAG pipeline.")
        p.add_argument("--no-recency", action="store_true", help="Disable git-recency boosting in the RAG pipeline.")
        p.add_argument("--rag-rebuild", action="store_true", help="Force a full CodeIndexer.build() instead of incremental reindex.")
        p.add_argument("--dry-run", action="store_true", help="Build the agent, print wiring summary, exit without LLM call.")
        p.add_argument("--lock", action=argparse.BooleanOptionalAction, default=True, help="Acquire .agent/repo.lock so two agents don't trample each other. Enabled by default; use --no-lock to skip.")
        p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True, help="Auto-resume the most recent prior session into ConversationMemory. Enabled by default; use --no-resume to start fresh.")
        return p.parse_args(argv)

    # ---------- public ----------
    def run(self) -> int:
        cfg = self._load_config()
        self._apply_overrides(cfg)
        try:
            ctx = self._build(cfg)
        except Exception as e:
            sys.stderr.write(f"agent: build failed: {e}\n")
            return 2

        try:
            if self._args.dry_run:
                self._print_wiring(ctx)
                return 0

            if self._args.fix_tests is not None:
                return self._run_fix_tests(ctx)

            if self._args.repl:
                return self._run_repl(ctx)

            task = " ".join(self._args.task).strip()
            if not task:
                sys.stderr.write("agent: no task given. Try `agent \"list .py files\"` or --repl.\n")
                return 64
            return self._run_once(ctx, task)
        finally:
            self._shutdown(ctx)

    def _shutdown(self, ctx: dict) -> None:
        watcher = ctx.get("watcher")
        if watcher is not None:
            try:
                watcher.stop()
                if hasattr(watcher, "join"):
                    watcher.join(timeout=1.0)
            except Exception:
                pass
        mcp_registry = ctx.get("mcp_registry")
        if mcp_registry is not None and hasattr(mcp_registry, "close"):
            try:
                mcp_registry.close()
            except Exception:
                pass
        if ctx.get("lock") is not None:
            try:
                ctx["lock"].release()
            except Exception:
                pass

    def _run_once(self, ctx: dict, task: str) -> int:
        # AgentLoop now opens its own session via the injected SessionStore.

        ctx["telemetry"].log("agent.start", task=task[:200])
        
        framed_task = self._frame_task(task)
        try:
            result = ctx["loop"].run(framed_task)
        except Exception as e:
            ctx["telemetry"].log("agent.error", error=str(e))
            sys.stderr.write(f"agent: {type(e).__name__}: {e}\n")
            return 1
        
        ctx["telemetry"].log("agent.done", halted=result.halted, steps=result.steps, sid=result.session_id)

        if result.halted == "max_steps":
            sys.stderr.write(f"agent: stopped at max_steps ({result.steps}); {len(result.tool_log)} tool call(s).\n")
            for entry in result.tool_log:
                tag = "ok" if entry["ok"] else f"ERR: {entry['error']}"
                sys.stderr.write(f"  step {entry['step']:>2}  {entry['tool']:<10}  {tag}\n")
            return 1
        
        sys.stdout.write(result.final + ("\n" if not result.final.endswith("\n") else ""))
        
        return 0

    def _run_repl(self, ctx: dict) -> int:
        sys.stderr.write("agent REPL \u2014 Ctrl-D to exit.\n")
        while True:
            try:
                line = input("agent> ").strip()
            except (EOFError, KeyboardInterrupt):
                sys.stderr.write("\nbye\n"); return 0
            if not line:
                continue
            self._run_once(ctx, line)

    def _run_fix_tests(self, ctx: dict) -> int:
        pytest_args = (self._args.fix_tests or "").split() if isinstance(self._args.fix_tests, str) else []
        orch = TestFixOrchestrator(
            loop=ctx["loop"],
            sandbox=ctx["sandbox"],
            telemetry=ctx["telemetry"],
            max_retries=self._args.fix_retries,
        )
        outcome = orch.run(pytest_args)
        sys.stdout.write(outcome.summary + "\n")
        return 0 if outcome.passed else 1

    # ---------- private ----------
    def _load_config(self) -> AgentConfig:
        return ConfigLoader(Path(self._args.cwd).resolve()).load()

    @staticmethod
    def _resolve_prompts_dir(repo_root: Path) -> Path:
        """Resolve prompts dir with repo-local preference and package fallback."""
        repo_preferred = repo_root / "src" / "agent" / "prompts"
        repo_legacy = repo_root / "prompts"
        package_preferred = Path(__file__).resolve().parent / "prompts"
        package_legacy = Path(__file__).resolve().parents[2] / "prompts"

        for cand in (repo_preferred, repo_legacy, package_preferred, package_legacy):
            if cand.is_dir():
                return cand
        return repo_preferred

    def _apply_overrides(self, cfg: AgentConfig) -> None:
        if self._args.mode:        cfg.safety.mode = self._args.mode
        if self._args.provider:    cfg.llm.provider = self._args.provider
        if self._args.model:       cfg.llm.model = self._args.model
        if self._args.max_steps:   cfg.max_steps = self._args.max_steps
        if self._args.max_tokens:  cfg.llm.max_tokens = self._args.max_tokens
        if self._args.auto_approve: cfg.safety.auto_approve = True

    def _build(self, cfg: AgentConfig) -> dict:

        # --- config & paths ---
        # repo_root = "." # resolved from -C / --cwd
        # state_dir = ".agent" # auto-created under repo_root, contains all runtime state (sessions, memory, cache, index, logs)
        # max_steps = 12 # default max steps per task; overridden by --max-steps
        repo_root  = Path(cfg.repo_root).resolve()
        state_dir  = repo_root / cfg.state_dir
        state_dir.mkdir(parents=True, exist_ok=True)
        backup_dir = state_dir / "backups"
        log_path   = state_dir / "logs" / "telemetry.jsonl"

        # --- safety ---
        # mode          = "edit_and_run" # default permission mode (read_only|edit|edit_and_run), overridden by --mode
        # auto_approve  = false # whether to skip the y/n prompt before each write, overridden by --auto-approve
        # allow_network = false # whether to allow network access from the sandbox (default: false; overridden by cfg.sandbox.network)
        ignore = IgnoreMatcher.from_file(repo_root / ".agentignore")
        policy = PermissionPolicy(mode=Mode(cfg.safety.mode))
        gate   = SafetyGate(policy, ignore, repo_root)

        # --- sandbox ---
        # kind      = "local" # "local" (default) or "docker" (if docker available and cfg.sandbox.kind == "docker")
        # cpu       = 1.0 # default CPU shares for sandboxed processes (overridden by cfg.sandbox.cpu)
        # memory_mb = 1024 # default memory limit in MB for sandboxed processes (overridden by cfg.sandbox.memory_mb)
        # timeout_s = 30 # default timeout in seconds for sandboxed processes (overridden by cfg.sandbox.timeout_s)
        # image     = "python:3.12-slim" # default Docker image for sandbox (overridden by cfg.sandbox.image)
        sb_pol  = SandboxPolicy(cpu=cfg.sandbox.cpu, memory_mb=cfg.sandbox.memory_mb,
                                timeout_s=cfg.sandbox.timeout_s, image=cfg.sandbox.image,
                                network=cfg.safety.allow_network)
        sandbox: Sandbox
        if (cfg.sandbox.kind or "local").lower() == "docker":
            sandbox = DockerSandbox(sb_pol, repo_root, image=cfg.sandbox.image)
            if not sandbox.available():
                sys.stderr.write("agent: docker not available; falling back to LocalSandbox.\n")
                sandbox = LocalSandbox(sb_pol, repo_root)
        else:
            sandbox = LocalSandbox(sb_pol, repo_root)

        # --- patch ---
        # PatchApplier handles writing files and applying diffs, with safety backups and approval.
        applier = PatchApplier(repo_root, backup_dir)

        # --- telemetry & persistence ---
        telemetry = TelemetryLogger(log_path)
        # SessionStore writes the main DB at: state_dir/sessions/sessions.sqlite
        sessions  = SessionStore(state_dir / "sessions")
        memory    = ConversationMemory(
            state_dir / "memory" / "conversation.jsonl",
            indent=getattr(getattr(cfg, "memory", None), "jsonl_indent", None),
        )
        budget    = ContextBudget()

        # --- resume prior session into ConversationMemory ---
        resume_sid: str | None = None
        if self._args.resume:
            try:
                all_sessions = sessions.list_sessions(status=None)
                if all_sessions:
                    most_recent = max(all_sessions, key=lambda s: s.get('created') or s.get('updated') or 0)
                    resume_sid = most_recent.get('id')
                    if resume_sid:
                        print(f"\nagent: starting up; auto-resuming session {resume_sid}...")
                    else:
                        print("\nagent: starting up; no valid session to resume.")
                else:
                    print("\nagent: starting up; no prior sessions found.")
            except Exception as e:
                print(f"\nagent: auto-resume failed: {e}; starting fresh.")
                sys.stderr.write(f"agent: auto-resume failed — {e}\n")
        else:
            print("\nagent: starting up...")

        if resume_sid:
            try:
                prior = sessions.load_messages(resume_sid)
                print("\nsession prior loaded: ", len(prior), "messages")
            except Exception as e:
                print(f"agent: failed to load prior session {resume_sid!r}: {e}")
                sys.stderr.write(f"agent: --resume {resume_sid!r} failed \u2014 {e}\n")
                prior = []

            from agent.llm.base import Message as _Msg
            for msg in prior:
                role = msg.get("role")
                content = msg.get("content", "")
                if role and isinstance(content, str):
                    try:
                        memory.append(_Msg(role=role, content=content))
                    except Exception:
                        pass
            telemetry.log("agent.resumed", sid=resume_sid, messages=len(prior))

        # --- lock (optional) ---
        # File-based mutex (--lock) preventing concurrent agents from editing the same repo.
        lock = RepoLock(state_dir / "repo.lock") if self._args.lock else None
        if lock is not None and not lock.acquire():
            raise RuntimeError(f"repo locked: {state_dir / 'repo.lock'} (another agent is running)")

        try:
            return self._build_inner(
                cfg, repo_root, state_dir, backup_dir, log_path,
                ignore, telemetry, sessions, memory, budget, lock,
                gate, sandbox, applier
            )
        except Exception:
            if lock is not None:
                lock.release()
            raise

    def _build_inner(self, cfg, repo_root, state_dir, backup_dir, log_path,
                     ignore, telemetry, sessions, memory, budget, lock,
                     gate, sandbox, applier) -> dict:
        
        # --- approver (wired into WriteFileTool below) ---
        approver = CliApprover(DiffViewer(), auto_approve=cfg.safety.auto_approve)

        # --- LLM stack: base [→ ModelRouter] → StreamingLLM → Tracing → Redacting → PromptCache → Resilient ---
        provider = (cfg.llm.provider or "local").lower()
        # Provider-specific env fallback: the SDK-standard variable for
        # each vendor wins over a generic AGENT_LLM_API_KEY when both
        # are set, so a stale "dummy" placeholder in the shell can't
        # mask a real key the user just exported for this provider.
        env_key = {
            "anthropic": "ANTHROPIC_API_KEY",
            "openai":    "OPENAI_API_KEY",
            "gemini":    "GOOGLE_API_KEY",
            "grok":      "XAI_API_KEY",
        }.get(provider)
        
        if env_key and os.environ.get(env_key):
            cfg.llm.api_key = os.environ[env_key]
        if provider == "anthropic":
            base: LLMClient = AnthropicClient(api_key=cfg.llm.api_key, model=cfg.llm.model)
        elif provider == "openai":
            base = OpenAIClient(api_key=cfg.llm.api_key, model=cfg.llm.model)
        elif provider == "gemini":
            base = GeminiClient(api_key=cfg.llm.api_key, model=cfg.llm.model)
        elif provider == "grok":
            base = GrokClient(api_key=cfg.llm.api_key, model=cfg.llm.model)
        elif provider == "router":
            free: LLMClient = LocalLLMClient(model=cfg.llm.model, base_url=cfg.llm.base_url)
            paid: LLMClient | None = self._build_paid_client(cfg)
            base = ModelRouter(free=free, paid=paid, prefer=self._args.router_prefer)
        else:
            base = LocalLLMClient(model=cfg.llm.model, base_url=cfg.llm.base_url)

        # StreamingLLM is innermost (closest to base) so outer decorators see a
        # uniform LLMClient surface; opt-in via --stream so non-streaming runs
        # don't pay the wrapper cost.
        if self._args.stream:
            base = StreamingLLM(base)

        llm: LLMClient = TracingLLM(base, telemetry, CostCalculator())
        if not self._args.no_redact:
            llm = RedactingLLM(llm, Redactor())
        if not self._args.no_cache:
            llm = PromptCache(llm, state_dir / "cache")
        llm = ResilientLLM(llm, max_retries=2)

        # --- tools ---
        on_change_holder: dict = {"cb": None}              # filled below if RAG enabled
        def _on_change(paths: list[str]) -> None:
            cb = on_change_holder["cb"]
            if cb is not None:
                cb(paths)

        tools: list[Tool] = [
            ReadFileTool(repo_root),
            SearchTool(repo_root),
            WriteFileTool(applier, gate, approver=approver, repo_root=repo_root, on_change=_on_change),
            ApplyPatchTool(applier, approver=approver, on_change=_on_change),
            EditSearchReplaceTool(applier, gate, approver=approver, on_change=_on_change),
            EditUnifiedDiffTool(applier, gate, approver=approver, on_change=_on_change),
            EditSymbolTool(applier, gate, approver=approver, on_change=_on_change),
            RenameSymbolTool(applier, gate, approver=approver, on_change=_on_change),
            CreateFileTool(applier, gate, approver=approver, on_change=_on_change),
            DeleteFileTool(applier, gate, approver=approver, on_change=_on_change),
            RunShellTool(sandbox, gate),
            GitOpsTool(repo_root),
            AstQueryTool(repo_root),
        ]

        # --- RAG (default ON; opt out via --no-rag) ---
        rag_info: dict = {"enabled": False}
        watcher = None
        rag_requested = (
            not self._args.no_rag
            or self._args.rag
            or self._args.reindex
            or self._args.watch
        )
        if rag_requested and not self._args.no_rag:
            rag_tool, rag_info, indexer = self._build_rag(
                cfg, repo_root, ignore, telemetry, llm,
            )
            if rag_tool is not None:
                tools.append(rag_tool)
            if indexer is not None:
                on_change_holder["cb"] = indexer.update
                if self._args.watch:
                    watcher = IndexWatcher.start(repo_root, indexer)
                    if watcher is None:
                        sys.stderr.write(
                            "agent: --watch requested but `watchdog` not installed; "
                            "reindex stays manual.\n"
                        )
                    else:
                        telemetry.log("rag.watcher_started", repo=str(repo_root))

        registry = ToolRegistry(tools)

        # --- MCP servers (local built-in + opt-in external stdio servers) ---
        mcp_registry: McpRegistry | None = None
        mcp_info: dict = {"enabled": False, "servers": [], "tools": 0}
        mcp_configs = self._build_mcp_configs(repo_root)
        if mcp_configs:
            mcp_registry = McpRegistry(mcp_configs)
            mcp_tools = mcp_registry.register_into(registry)
            mcp_info = {
                "enabled": True,
                "servers": [cfg.name for cfg in mcp_configs],
                "tools": len(mcp_tools),
            }
        prompts_dir = self._resolve_prompts_dir(repo_root)

        # --- system prompt ---
        sys_prompt = SystemPrompt(prompts_dir / "system.md", repo_root).render()

        # --- planner (opt-in) ---
        planner: Planner | None = None
        if self._args.planner:
            planner_prompt_path = prompts_dir / "planner.md"
            if planner_prompt_path.exists():
                planner_prompt = planner_prompt_path.read_text(encoding="utf-8")
            else:
                planner_prompt = (
                    "You are a planning assistant. Decompose the user's task into 1-7 "
                    "concrete steps. Reply ONLY with JSON of the form "
                    '{"goal": "...", "steps": ["...", "..."]}.'
                )
            planner = Planner(llm, planner_prompt)

        # --- loop ---
        loop = AgentLoop(llm, registry, sys_prompt,
                         max_steps=cfg.max_steps, telemetry=telemetry,
                         memory=memory, budget=budget,
                         planner=planner, sessions=sessions, approver=approver,
                         max_tokens=cfg.llm.max_tokens,
                         temperature=cfg.llm.temperature)

        return {
            "cfg": cfg, "telemetry": telemetry, "llm": llm, "registry": registry,
            "loop": loop, "sandbox": sandbox, "gate": gate, "approver": approver,
            "sessions": sessions, "lock": lock,
            "memory": memory, "budget": budget,
            "planner": planner,
            "rag": rag_info, "watcher": watcher,
            "mcp": mcp_info, "mcp_registry": mcp_registry,
        }

    # ---------- RAG factories ----------
    def _build_rag(
        self,
        cfg:       AgentConfig,
        repo_root: Path,
        ignore:    IgnoreMatcher,
        telemetry: TelemetryLogger,
        llm:       LLMClient,
    ) -> tuple[RagSearchTool | None, dict, Indexer | None]:
        info: dict = {"enabled": False}
        try:
            embedder = self._build_embedder(cfg)
            store    = self._build_store(cfg, repo_root)
            bm25     = self._build_bm25(cfg)
        except (ImportError, RuntimeError) as e:
            sys.stderr.write(f"agent: RAG disabled \u2014 {e}\n")
            telemetry.log("rag.disabled", error=str(e))
            return None, info, None

        indexer = Indexer(
            repo_root=repo_root, chunker=AstChunker(),
            embedder=embedder, store=store, bm25=bm25, ignore=ignore,
        )

        # Optional SCIP graph for cross-file go-to-def in the pipeline.
        # Default ON (index.scip); auto-generates scip_pb2.py and index.scip
        # if missing. Silently skipped if generation fails.
        scip_graph = None
        scip_path = self._args.scip
        if scip_path:
            resolved = Path(scip_path) if Path(scip_path).is_absolute() else repo_root / scip_path
           
            # Auto-generate scip_pb2.py (protobuf reader) if not installed.
            ScipGraph.ensure_scip_pb2()
           
            # Auto-generate index.scip if the file doesn't exist yet.
            if not resolved.is_file():
                ScipGraph.ensure_index(repo_root, output=resolved)
           
            if resolved.is_file():
                try:
                    scip_graph = ScipGraph(str(resolved))
                    n_docs = len(scip_graph.idx.documents) if scip_graph.idx else 0
                    if n_docs > 0:
                        print(f"agent: loaded SCIP graph with {n_docs} documents from {resolved}")
                        telemetry.log("rag.scip_loaded", path=str(resolved))
                    else:
                        sys.stderr.write(f"agent: SCIP index is empty (0 documents) — skipping\n")
                        scip_graph = None
                except Exception as e:
                    sys.stderr.write(f"agent: --scip load failed \u2014 {e}\n")
                    telemetry.log("rag.scip_failed", error=str(e))

        # Stage toggles wired from CLI flags onto RagConfig.
        from agent.core.rag.types import RagConfig as _RagCfg
        rcfg = _RagCfg()
        if self._args.no_rerank:  rcfg.use_rerank  = False
        if self._args.no_mmr:     rcfg.use_mmr     = False
        if self._args.no_graph:   rcfg.use_graph   = False
        if self._args.no_recency: rcfg.use_recency = False

        info.update({
            "enabled":  True,
            "embedder": type(embedder).__name__,
            "store":    type(store).__name__,
            "bm25":     type(bm25).__name__,
            "chunks":   len(store) if hasattr(store, "__len__") else None,
            "rerank":   rcfg.use_rerank,
            "mmr":      rcfg.use_mmr,
            "graph":    rcfg.use_graph and scip_graph is not None,
            "recency":  rcfg.use_recency,
            "scip":     scip_graph is not None,
        })

        # Reindex if forced (--reindex or --rag-rebuild), or if persisted store is empty.
        needs_build = (
            self._args.reindex
            or self._args.rag_rebuild
            or (hasattr(store, "__len__") and len(store) == 0)
        )
        if needs_build:
            try:
                if self._args.rag_rebuild and hasattr(indexer, "build"):
                    n = indexer.build()
                else:
                    n = indexer.reindex()
                info["chunks"] = n
                telemetry.log("rag.reindex", chunks=n, full=bool(self._args.rag_rebuild))
            except (ImportError, RuntimeError) as e:
                sys.stderr.write(f"agent: reindex failed, RAG disabled \u2014 {e}\n")
                telemetry.log("rag.reindex_failed", error=str(e))
                return None, {"enabled": False}, None

        pipeline = RagPipeline(
            embedder=embedder, vector_store=store, bm25=bm25,
            cfg=rcfg, scip_graph=scip_graph, repo_path=repo_root, llm=llm,
        )
        return RagSearchTool(pipeline), info, indexer

    def _build_embedder(self, cfg: AgentConfig) -> Embedder:
        kind = (cfg.index.embedder or "local").lower()
        if kind == "local":
            return LocalEmbedder()
        raise RuntimeError(f"embedder backend not implemented: {kind!r} (only 'local' is wired)")

    def _build_store(self, cfg: AgentConfig, repo_root: Path) -> VectorStore:
        kind = (cfg.index.store or "numpy").lower()
        if kind == "numpy":
            return NumpyCosineStore(repo_root / cfg.index.persist_dir)
        raise RuntimeError(f"store backend not implemented: {kind!r} (only 'numpy' is wired)")

    def _build_bm25(self, cfg: AgentConfig) -> BM25Index:
        kind = (cfg.index.bm25 or "fastembed").lower()
        if kind == "fastembed":
            return FastembedBM25Index()
        if kind in {"rank", "rank_bm25"}:
            return RankBM25Index()
        raise RuntimeError(f"bm25 backend not implemented: {kind!r}")

    # ---------- ModelRouter / MCP factories ----------
    def _build_mcp_configs(self, repo_root: Path) -> list[McpServerConfig]:
        configs: list[McpServerConfig] = []
        if self._args.mcp_local:
            configs.append(
                McpServerConfig(
                    name="local",
                    command=[sys.executable, "-m", "agent.integrations.mcp.local_server"],
                    cwd=str(repo_root),
                )
            )
        for name, cmd in self._parse_mcp_specs(self._args.mcp):
            command: str | list[str]
            if len(cmd) == 1 and cmd[0].startswith(("http://", "https://")):
                command = cmd[0]
            else:
                command = cmd
            configs.append(McpServerConfig(name=name, command=command))
        return configs

    def _build_paid_client(self, cfg: AgentConfig) -> LLMClient | None:
        kind = (self._args.paid_provider or "").lower()
        if not kind:
            return None
        model = self._args.paid_model or cfg.llm.model
        if kind == "anthropic":
            return AnthropicClient(api_key=cfg.llm.api_key, model=model)
        if kind == "openai":
            return OpenAIClient(api_key=cfg.llm.api_key, model=model)
        if kind == "gemini":
            return GeminiClient(api_key=cfg.llm.api_key, model=model)
        if kind == "grok":
            return GrokClient(api_key=cfg.llm.api_key, model=model)
        return None

    @staticmethod
    def _parse_mcp_specs(specs: list[str]) -> list[tuple[str, list[str]]]:
        out: list[tuple[str, list[str]]] = []
        for raw in specs:
            if "=" not in raw:
                raise RuntimeError(f"--mcp expects NAME=CMD, got: {raw!r}")
            name, cmd = raw.split("=", 1)
            name = name.strip()
            cmd_parts = [p for p in cmd.strip().split() if p]
            if not name or not cmd_parts:
                raise RuntimeError(f"--mcp invalid spec: {raw!r}")
            out.append((name, cmd_parts))
        return out

    def _print_wiring(self, ctx: dict) -> None:
        print("Agent wiring:")
        for k, v in ctx.items():
            if k in {"rag", "mcp", "mcp_registry"}:
                continue
            print(f"  {k:10s} = {type(v).__name__}")
        print(f"  tools      = {ctx['registry'].names()}")
        rag = ctx.get("rag") or {}
        if rag.get("enabled"):
            stages = " ".join(
                k for k in ("rerank", "mmr", "graph", "recency")
                if rag.get(k)
            ) or "-"
            print(f"  rag        = embedder={rag['embedder']} store={rag['store']} "
                  f"bm25={rag['bm25']} chunks={rag.get('chunks')} "
                  f"stages=[{stages}] scip={rag.get('scip', False)}")
        else:
            print("  rag        = disabled (use --rag to enable)")
        if ctx.get("watcher") is not None:
            print("  watcher    = active (watchdog)")
        mcp = ctx.get("mcp") or {}
        if mcp.get("enabled"):
            print(f"  mcp        = servers={mcp.get('servers')} tools={mcp.get('tools')}")
        else:
            print("  mcp        = disabled (use --mcp NAME=CMD to enable)")
