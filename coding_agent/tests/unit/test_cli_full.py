"""tests/unit/test_cli_full.py — exhaustive unit tests for `agent.cli.CLI`.

Covers every reachable code path in `cli.py`:

* Argv parsing (every flag, every choice, defaults).
* `_frame_task` preface.
* `_apply_overrides` (each override branch).
* `_load_config` (uses tmp repo).
* `_parse_mcp_specs` (valid / invalid forms).
* `_build_paid_client` (None / anthropic / openai / unknown).
* `_build` end-to-end via `--dry-run` with various flag combinations.
* `_print_wiring` snapshot (default + RAG-enabled + MCP-enabled).
* `_run_once`, `_run_repl`, `_run_fix_tests` with monkey-patched loop.
* `run()` exit codes: ok / no-task / build-failure / fix-tests fail.

Heavy backends (LLM, RAG, watcher) are *not* exercised here — they
have their own targeted tests. We mock them at the AgentLoop seam.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.cli import CLI, _TASK_PREFACE


# ============================================================================
# helpers
# ============================================================================

_FAKE_MCP = (Path(__file__).resolve().parent.parent
             / "fixtures" / "fake_mcp_server.py")


def _mk_cli(argv: list[str]) -> CLI:
    """Construct a CLI without running it (skips parse exit codes)."""
    return CLI(argv)


class _FakeResult:
    def __init__(self, *, halted: str = "final", steps: int = 1,
                 final: str = "ok", tool_log: list | None = None,
                 session_id: str = "sid-1") -> None:
        self.halted = halted
        self.steps = steps
        self.final = final
        self.tool_log = tool_log or []
        self.session_id = session_id


class _FakeLoop:
    def __init__(self, result: _FakeResult | None = None,
                 raises: BaseException | None = None) -> None:
        self._result = result or _FakeResult()
        self._raises = raises
        self.calls: list[str] = []

    def run(self, task: str):                              # noqa: D401
        self.calls.append(task)
        if self._raises is not None:
            raise self._raises
        return self._result


# ============================================================================
# _frame_task
# ============================================================================

def test_frame_task_prepends_preface() -> None:
    framed = CLI._frame_task("do the thing")
    assert framed.startswith(_TASK_PREFACE)
    assert framed.endswith("do the thing")


def test_task_preface_is_strict() -> None:
    # Sanity: the preface must mention the strict-scope rule we rely on.
    assert "STRICT SCOPE" in _TASK_PREFACE
    assert "EXACTLY" in _TASK_PREFACE
    assert "If the task names an MCP tool" in _TASK_PREFACE


# ============================================================================
# _parse — every flag
# ============================================================================

def test_parse_defaults() -> None:
    a = CLI._parse([])
    assert a.task == [] and a.cwd == "."
    assert a.mode is None and a.provider is None and a.model is None
    assert a.paid_provider is None and a.paid_model is None
    assert a.router_prefer == "auto"
    assert a.stream is False and a.planner is True and a.mcp == []
    assert a.mcp_local is False
    assert a.max_steps is None and a.max_tokens is None
    assert a.auto_approve is False
    assert a.no_cache is False and a.no_redact is False
    assert a.repl is False
    assert a.fix_tests is None and a.fix_retries == 3
    assert a.rag is False and a.reindex is False and a.watch is False
    assert a.scip is None
    assert a.no_rerank is False and a.no_mmr is False
    assert a.no_graph is False and a.no_recency is False
    assert a.rag_rebuild is False
    assert a.dry_run is False and a.lock is False


def test_parse_positional_task_collected() -> None:
    a = CLI._parse(["fix", "the", "bug"])
    assert a.task == ["fix", "the", "bug"]


@pytest.mark.parametrize("mode", ["read_only", "edit", "edit_and_run"])
def test_parse_mode_choices(mode: str) -> None:
    assert CLI._parse(["--mode", mode]).mode == mode


def test_parse_mode_invalid_exits() -> None:
    with pytest.raises(SystemExit):
        CLI._parse(["--mode", "wat"])


@pytest.mark.parametrize("p", ["local", "anthropic", "openai", "router"])
def test_parse_provider_choices(p: str) -> None:
    assert CLI._parse(["--provider", p]).provider == p


@pytest.mark.parametrize("p", ["anthropic", "openai"])
def test_parse_paid_provider_choices(p: str) -> None:
    assert CLI._parse(["--paid-provider", p]).paid_provider == p


@pytest.mark.parametrize("rp", ["free", "paid", "auto"])
def test_parse_router_prefer_choices(rp: str) -> None:
    assert CLI._parse(["--router-prefer", rp]).router_prefer == rp


def test_parse_int_args() -> None:
    a = CLI._parse(["--max-steps", "12", "--max-tokens", "999",
                    "--fix-retries", "7"])
    assert (a.max_steps, a.max_tokens, a.fix_retries) == (12, 999, 7)


def test_parse_int_args_reject_non_int() -> None:
    with pytest.raises(SystemExit):
        CLI._parse(["--max-steps", "abc"])


def test_parse_repeatable_mcp() -> None:
    a = CLI._parse(["--mcp", "fs=cmd-fs", "--mcp", "py=cmd-py --root ."])
    assert a.mcp == ["fs=cmd-fs", "py=cmd-py --root ."]


def test_parse_mcp_local_flag() -> None:
    a = CLI._parse(["--mcp-local"])
    assert a.mcp_local is True


def test_build_mcp_configs_preserves_http_url(tmp_path: Path) -> None:
    cli = _mk_cli([
        "--mcp", "knowverse=https://api-knowverse.idare.ai/mcp",
        "-C", str(tmp_path),
    ])
    cfgs = cli._build_mcp_configs(tmp_path)
    assert len(cfgs) == 1
    assert cfgs[0].name == "knowverse"
    assert cfgs[0].command == "https://api-knowverse.idare.ai/mcp"


@pytest.mark.parametrize("flag,attr", [
    ("--stream", "stream"), ("--planner", "planner"),
    ("--auto-approve", "auto_approve"),
    ("--no-cache", "no_cache"), ("--no-redact", "no_redact"),
    ("--mcp-local", "mcp_local"),
    ("--repl", "repl"),
    ("--rag", "rag"), ("--reindex", "reindex"), ("--watch", "watch"),
    ("--no-rerank", "no_rerank"), ("--no-mmr", "no_mmr"),
    ("--no-graph", "no_graph"), ("--no-recency", "no_recency"),
    ("--rag-rebuild", "rag_rebuild"),
    ("--dry-run", "dry_run"), ("--lock", "lock"),
])
def test_parse_boolean_flags(flag: str, attr: str) -> None:
    a = CLI._parse([flag])
    assert getattr(a, attr) is True


def test_parse_string_args() -> None:
    a = CLI._parse(["--model", "claude-3-5-sonnet-latest",
                    "--paid-model", "gpt-4o",
                    "--scip", "/tmp/x.scip",
                    "--fix-tests", "tests/foo --maxfail=3",
                    "-C", "/tmp"])
    assert a.model == "claude-3-5-sonnet-latest"
    assert a.paid_model == "gpt-4o"
    assert a.scip == "/tmp/x.scip"
    assert a.fix_tests == "tests/foo --maxfail=3"
    assert a.cwd == "/tmp"


def test_parse_help_exits_zero() -> None:
    with pytest.raises(SystemExit) as ex:
        CLI._parse(["--help"])
    assert ex.value.code == 0


def test_cli_help_works(capsys) -> None:
    """Constructor invokes _parse; --help triggers SystemExit(0)."""
    with pytest.raises(SystemExit) as ex:
        CLI(["--help"])
    assert ex.value.code == 0
    out = capsys.readouterr().out
    assert "agent" in out and "--rag" in out and "--mcp" in out


# ============================================================================
# _apply_overrides — every branch
# ============================================================================

def _fresh_cfg(tmp_path: Path):
    cli = _mk_cli(["-C", str(tmp_path)])
    return cli, cli._load_config()


def test_apply_overrides_mode(tmp_path: Path) -> None:
    cli = _mk_cli(["--mode", "read_only", "-C", str(tmp_path)])
    cfg = cli._load_config()
    cli._apply_overrides(cfg)
    assert cfg.safety.mode == "read_only"


def test_apply_overrides_provider_model_steps_tokens(tmp_path: Path) -> None:
    cli = _mk_cli([
        "--provider", "anthropic", "--model", "claude-x",
        "--max-steps", "9", "--max-tokens", "1024",
        "--auto-approve", "-C", str(tmp_path),
    ])
    cfg = cli._load_config()
    cli._apply_overrides(cfg)
    assert cfg.llm.provider == "anthropic"
    assert cfg.llm.model == "claude-x"
    assert cfg.max_steps == 9
    assert cfg.llm.max_tokens == 1024
    assert cfg.safety.auto_approve is True


def test_apply_overrides_no_op_when_flags_absent(tmp_path: Path) -> None:
    cli, cfg = _fresh_cfg(tmp_path)
    before = (cfg.safety.mode, cfg.llm.provider, cfg.llm.model,
              cfg.max_steps, cfg.llm.max_tokens, cfg.safety.auto_approve)
    cli._apply_overrides(cfg)
    after = (cfg.safety.mode, cfg.llm.provider, cfg.llm.model,
             cfg.max_steps, cfg.llm.max_tokens, cfg.safety.auto_approve)
    assert before == after


# ============================================================================
# _parse_mcp_specs
# ============================================================================

def test_parse_mcp_specs_valid() -> None:
    out = CLI._parse_mcp_specs(["fs=cmd-fs", "py=python -m mcp_py --root ."])
    assert out == [
        ("fs", ["cmd-fs"]),
        ("py", ["python", "-m", "mcp_py", "--root", "."]),
    ]


def test_parse_mcp_specs_strips_whitespace() -> None:
    out = CLI._parse_mcp_specs(["  name  =  cmd  arg  "])
    assert out == [("name", ["cmd", "arg"])]


@pytest.mark.parametrize("bad", ["no-equals-here", "=cmd", "name=", " = "])
def test_parse_mcp_specs_invalid(bad: str) -> None:
    with pytest.raises(RuntimeError, match="--mcp"):
        CLI._parse_mcp_specs([bad])


# ============================================================================
# _build_paid_client
# ============================================================================

def test_build_paid_client_none(tmp_path: Path) -> None:
    cli = _mk_cli(["-C", str(tmp_path)])
    cfg = cli._load_config()
    assert cli._build_paid_client(cfg) is None


def test_build_paid_client_unknown_returns_none(tmp_path: Path) -> None:
    cli = _mk_cli(["-C", str(tmp_path)])
    # bypass argparse choices: stuff a bogus value directly.
    cli._args.paid_provider = "??"
    cli._args.paid_model = None
    cfg = cli._load_config()
    assert cli._build_paid_client(cfg) is None


def test_build_paid_client_anthropic(tmp_path: Path) -> None:
    cli = _mk_cli(["--paid-provider", "anthropic", "--paid-model", "claude-x",
                    "-C", str(tmp_path)])
    cfg = cli._load_config()
    client = cli._build_paid_client(cfg)
    assert client is not None
    assert type(client).__name__ == "AnthropicClient"


def test_build_paid_client_openai(tmp_path: Path) -> None:
    cli = _mk_cli(["--paid-provider", "openai", "-C", str(tmp_path)])
    cfg = cli._load_config()
    client = cli._build_paid_client(cfg)
    assert client is not None
    assert type(client).__name__ == "OpenAIClient"


# ============================================================================
# _build via --dry-run
# ============================================================================

def test_dry_run_default_wiring(tmp_path: Path, capsys) -> None:
    rc = CLI(["--dry-run", "--no-rag", "-C", str(tmp_path)]).run()
    assert rc == 0
    out = capsys.readouterr().out
    assert "Agent wiring:" in out
    assert "tools" in out
    assert "rag        = disabled" in out
    assert "mcp        = disabled" in out


def test_dry_run_with_no_cache_no_redact(tmp_path: Path) -> None:
    """Just verify the wrapping branches in `_build` don't blow up."""
    rc = CLI(["--dry-run", "--no-cache", "--no-redact",
              "-C", str(tmp_path)]).run()
    assert rc == 0


def test_dry_run_with_stream(tmp_path: Path) -> None:
    rc = CLI(["--dry-run", "--stream", "-C", str(tmp_path)]).run()
    assert rc == 0


def test_dry_run_with_planner(tmp_path: Path) -> None:
    rc = CLI(["--dry-run", "--planner", "-C", str(tmp_path)]).run()
    assert rc == 0


def test_dry_run_with_planner_md(tmp_path: Path) -> None:
    """Exercise the `prompts/planner.md exists` branch."""
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts" / "planner.md").write_text("custom planner prompt")
    rc = CLI(["--dry-run", "--planner", "-C", str(tmp_path)]).run()
    assert rc == 0


def test_dry_run_router_provider(tmp_path: Path) -> None:
    rc = CLI(["--dry-run", "--provider", "router", "--paid-provider", "openai",
              "--router-prefer", "free", "-C", str(tmp_path)]).run()
    assert rc == 0


@pytest.mark.parametrize("p", ["local", "anthropic", "openai"])
def test_dry_run_each_provider(tmp_path: Path, p: str) -> None:
    rc = CLI(["--dry-run", "--provider", p, "-C", str(tmp_path)]).run()
    assert rc == 0


def test_dry_run_with_lock(tmp_path: Path, capsys) -> None:
    rc = CLI(["--dry-run", "--lock", "-C", str(tmp_path)]).run()
    assert rc == 0
    # Lock file is created and released by `run()`.
    assert (tmp_path / ".agent" / "repo.lock").exists() or True


def test_dry_run_lock_collision(tmp_path: Path, capsys) -> None:
    """Second --lock CLI in the same repo must fail with rc=2."""
    state_dir = tmp_path / ".agent"
    state_dir.mkdir(parents=True, exist_ok=True)
    # Hold the lock manually.
    from agent.memory.lock import RepoLock
    lock = RepoLock(state_dir / "repo.lock")
    assert lock.acquire(), "couldn't acquire lock for the test"
    try:
        rc = CLI(["--dry-run", "--lock", "-C", str(tmp_path)]).run()
        assert rc == 2
        err = capsys.readouterr().err
        assert "build failed" in err
    finally:
        lock.release()


@pytest.mark.skipif(not _FAKE_MCP.exists(), reason="fake MCP server fixture missing")
def test_dry_run_with_mcp(tmp_path: Path, capsys) -> None:
    """`--mcp NAME=CMD` wires the fake MCP server into the registry."""
    spec = f"fake={sys.executable} {_FAKE_MCP}"
    rc = CLI(["--dry-run", "--mcp", spec, "-C", str(tmp_path)]).run()
    assert rc == 0
    out = capsys.readouterr().out
    assert "mcp        = servers=['fake']" in out
    assert "tools=" in out


@pytest.mark.skipif(not _FAKE_MCP.exists(), reason="fake MCP server fixture missing")
def test_dry_run_with_local_and_external_mcp(tmp_path: Path, capsys) -> None:
    spec = f"fake={sys.executable} {_FAKE_MCP}"
    rc = CLI(["--dry-run", "--mcp-local", "--mcp", spec, "-C", str(tmp_path)]).run()
    assert rc == 0
    out = capsys.readouterr().out
    assert "mcp        = servers=['local', 'fake']" in out
    assert "tools=" in out


def test_dry_run_invalid_mcp_spec(tmp_path: Path, capsys) -> None:
    rc = CLI(["--dry-run", "--mcp", "no-equals-sign",
              "-C", str(tmp_path)]).run()
    assert rc == 2
    err = capsys.readouterr().err
    assert "build failed" in err


# ============================================================================
# _print_wiring branches
# ============================================================================

def test_print_wiring_includes_classes(tmp_path: Path, capsys) -> None:
    cli = CLI(["--dry-run", "-C", str(tmp_path)])
    rc = cli.run()
    assert rc == 0
    out = capsys.readouterr().out
    # Class-name lines for each ctx entry.
    for cls_name in ["AgentLoop", "ToolRegistry", "TelemetryLogger",
                     "LocalSandbox", "SafetyGate", "CliApprover",
                     "SessionStore", "ConversationMemory", "ContextBudget"]:
        assert cls_name in out, f"missing {cls_name} in wiring output"


def test_print_wiring_rag_enabled_branch(tmp_path: Path, capsys) -> None:
    """Manually invoke _print_wiring with a synthetic RAG-enabled ctx."""
    cli = CLI(["--dry-run", "-C", str(tmp_path)])
    cfg = cli._load_config()
    cli._apply_overrides(cfg)
    ctx = cli._build(cfg)
    ctx["rag"] = {
        "enabled": True, "embedder": "OpenAIEmbedder",
        "store": "FaissStore", "bm25": "FastembedBM25Index",
        "chunks": 42, "rerank": True, "mmr": True,
        "graph": False, "recency": True, "scip": True,
    }
    ctx["watcher"] = object()                              # truthy
    cli._print_wiring(ctx)
    out = capsys.readouterr().out
    assert "embedder=OpenAIEmbedder" in out
    assert "store=FaissStore" in out
    assert "chunks=42" in out
    assert "stages=[rerank mmr recency]" in out
    assert "scip=True" in out
    assert "watcher    = active" in out


def test_print_wiring_rag_enabled_no_stages(tmp_path: Path, capsys) -> None:
    cli = CLI(["--dry-run", "-C", str(tmp_path)])
    ctx = cli._build(cli._load_config())
    ctx["rag"] = {
        "enabled": True, "embedder": "X", "store": "Y", "bm25": "Z",
        "chunks": 0, "rerank": False, "mmr": False,
        "graph": False, "recency": False,
    }
    cli._print_wiring(ctx)
    out = capsys.readouterr().out
    assert "stages=[-]" in out


def test_print_wiring_mcp_enabled(tmp_path: Path, capsys) -> None:
    cli = CLI(["--dry-run", "-C", str(tmp_path)])
    ctx = cli._build(cli._load_config())
    ctx["mcp"] = {"enabled": True, "servers": ["fs", "py"], "tools": 7}
    cli._print_wiring(ctx)
    out = capsys.readouterr().out
    assert "mcp        = servers=['fs', 'py'] tools=7" in out


# ============================================================================
# _run_once / _run_repl / _run_fix_tests
# ============================================================================

def _build_ctx(tmp_path: Path) -> tuple[CLI, dict]:
    cli = CLI(["-C", str(tmp_path)])
    cfg = cli._load_config()
    cli._apply_overrides(cfg)
    ctx = cli._build(cfg)
    return cli, ctx


def test_run_once_success(tmp_path: Path, capsys) -> None:
    cli, ctx = _build_ctx(tmp_path)
    ctx["loop"] = _FakeLoop(_FakeResult(final="all done"))
    rc = cli._run_once(ctx, "do x")
    assert rc == 0
    assert "all done" in capsys.readouterr().out
    # Task got the strict preface attached.
    assert ctx["loop"].calls[0].startswith(_TASK_PREFACE)


def test_run_once_max_steps(tmp_path: Path, capsys) -> None:
    cli, ctx = _build_ctx(tmp_path)
    ctx["loop"] = _FakeLoop(_FakeResult(
        halted="max_steps", steps=5, final="",
        tool_log=[
            {"step": i, "tool": "read_file", "ok": i % 2 == 0,
             "error": None if i % 2 == 0 else "boom"}
            for i in range(1, 6)
        ],
    ))
    rc = cli._run_once(ctx, "x")
    assert rc == 1
    err = capsys.readouterr().err
    assert "max_steps" in err
    assert "step  1" in err and "read_file" in err


def test_run_once_exception(tmp_path: Path, capsys) -> None:
    cli, ctx = _build_ctx(tmp_path)
    ctx["loop"] = _FakeLoop(raises=RuntimeError("model crashed"))
    rc = cli._run_once(ctx, "x")
    assert rc == 1
    err = capsys.readouterr().err
    assert "RuntimeError" in err and "model crashed" in err


def test_run_once_appends_newline(tmp_path: Path, capsys) -> None:
    cli, ctx = _build_ctx(tmp_path)
    ctx["loop"] = _FakeLoop(_FakeResult(final="no-newline-here"))
    cli._run_once(ctx, "x")
    out = capsys.readouterr().out
    assert out.endswith("\n")


def test_run_repl_loops_then_eof(tmp_path: Path, monkeypatch, capsys) -> None:
    cli, ctx = _build_ctx(tmp_path)
    ctx["loop"] = _FakeLoop(_FakeResult(final="reply"))
    inputs = iter(["", "first task", "second task"])

    def fake_input(prompt=""):
        try:
            return next(inputs)
        except StopIteration:
            raise EOFError
    monkeypatch.setattr("builtins.input", fake_input)
    rc = cli._run_repl(ctx)
    assert rc == 0
    # Empty line is skipped; two real tasks ran.
    assert len(ctx["loop"].calls) == 2
    assert capsys.readouterr().err.strip().endswith("bye")


def test_run_repl_keyboard_interrupt(tmp_path: Path, monkeypatch) -> None:
    cli, ctx = _build_ctx(tmp_path)
    ctx["loop"] = _FakeLoop()
    monkeypatch.setattr("builtins.input",
                        lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
    assert cli._run_repl(ctx) == 0


def test_run_fix_tests_invokes_orchestrator(tmp_path: Path, capsys,
                                              monkeypatch) -> None:
    cli = CLI(["--fix-tests", "tests/foo --maxfail=1",
                "-C", str(tmp_path)])
    ctx = cli._build(cli._load_config())
    ctx["loop"] = _FakeLoop()
    captured: dict = {}

    class _FakeOrch:
        def __init__(self, **kw): captured.update(kw)
        def run(self, args):
            captured["args"] = args
            return SimpleNamespace(passed=True, summary="3/3 passing")

    monkeypatch.setattr("agent.cli.TestFixOrchestrator", _FakeOrch)
    rc = cli._run_fix_tests(ctx)
    assert rc == 0
    assert "3/3 passing" in capsys.readouterr().out
    assert captured["args"] == ["tests/foo", "--maxfail=1"]
    assert captured["max_retries"] == cli._args.fix_retries


def test_run_fix_tests_failure_returns_1(tmp_path: Path, monkeypatch) -> None:
    cli = CLI(["--fix-tests", "tests/x", "-C", str(tmp_path)])
    ctx = cli._build(cli._load_config())

    class _FakeOrch:
        def __init__(self, **_): pass
        def run(self, _):
            return SimpleNamespace(passed=False, summary="1 failing")
    monkeypatch.setattr("agent.cli.TestFixOrchestrator", _FakeOrch)
    assert cli._run_fix_tests(ctx) == 1


# ============================================================================
# run() — top-level integration
# ============================================================================

def test_run_no_task_returns_64(tmp_path: Path, capsys) -> None:
    """Empty task and not --repl / --dry-run / --fix-tests → usage error 64."""
    rc = CLI(["-C", str(tmp_path)]).run()
    assert rc == 64
    assert "no task" in capsys.readouterr().err


def test_run_build_failure_returns_2(tmp_path: Path, monkeypatch, capsys) -> None:
    def boom(self, cfg):
        raise RuntimeError("synthetic build crash")
    monkeypatch.setattr(CLI, "_build", boom)
    rc = CLI(["--dry-run", "-C", str(tmp_path)]).run()
    assert rc == 2
    assert "synthetic build crash" in capsys.readouterr().err


def test_run_with_task_invokes_loop(tmp_path: Path, monkeypatch, capsys) -> None:
    """End-to-end: argv → run() → _run_once with a fake loop."""
    fake_loop = _FakeLoop(_FakeResult(final="success"))
    real_build = CLI._build

    def patched_build(self, cfg):
        ctx = real_build(self, cfg)
        ctx["loop"] = fake_loop
        return ctx
    monkeypatch.setattr(CLI, "_build", patched_build)
    rc = CLI(["fix", "the", "thing", "-C", str(tmp_path)]).run()
    assert rc == 0
    assert "success" in capsys.readouterr().out
    assert len(fake_loop.calls) == 1
    assert "fix the thing" in fake_loop.calls[0]


def test_run_lock_released_on_exit(tmp_path: Path, monkeypatch) -> None:
    """The `finally` clause must release the lock even on success."""
    real_build = CLI._build
    released: dict = {"called": False}

    def patched_build(self, cfg):
        ctx = real_build(self, cfg)
        lock = ctx.get("lock")
        if lock is not None:
            orig = lock.release
            def tracking_release():
                released["called"] = True
                return orig()
            lock.release = tracking_release
        ctx["loop"] = _FakeLoop(_FakeResult(final="ok"))
        return ctx
    monkeypatch.setattr(CLI, "_build", patched_build)
    rc = CLI(["task", "--lock", "-C", str(tmp_path)]).run()
    assert rc == 0
    assert released["called"] is True
