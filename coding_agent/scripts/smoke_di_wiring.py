"""Smoke-test #1 (AgentLoop DI) and #2 (CLI wiring) end-to-end without a real LLM.

Run with:  PYTHONPATH=src python scripts/smoke_di_wiring.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent.core.loop import AgentLoop
from agent.core.planner import Planner
from agent.llm.base import LLMClient, LLMResponse, Message
from agent.memory.session import SessionStore
from agent.review.approver_cli import CliApprover
from agent.review.diff_view import DiffViewer
from agent.tools.registry import ToolRegistry


class ScriptedLLM(LLMClient):
    """Yields a pre-baked sequence of LLMResponse objects."""

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._queue = list(responses)
        self.calls: list[list[Message]] = []

    def chat(self, messages, *, tools=None, temperature=0.2, max_tokens=1024) -> LLMResponse:  # noqa: ARG002
        self.calls.append(list(messages))
        if not self._queue:
            return LLMResponse(content="(exhausted)", tool_calls=[])
        return self._queue.pop(0)


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        sessions = SessionStore(root / "sessions")
        approver = CliApprover(DiffViewer(), auto_approve=True)

        # Planner LLM returns a JSON plan; main LLM returns a final answer with no tool calls.
        planner_llm = ScriptedLLM([
            LLMResponse(
                content='{"goal": "say hi", "steps": ["greet the user", "stop"]}',
                tool_calls=[],
            ),
        ])
        main_llm = ScriptedLLM([
            LLMResponse(content="Hello!", tool_calls=[]),
        ])

        planner = Planner(planner_llm, "PLANNER PROMPT")
        registry = ToolRegistry([])

        loop = AgentLoop(
            llm=main_llm,
            registry=registry,
            system_prompt="SYS",
            max_steps=3,
            planner=planner,
            sessions=sessions,
            approver=approver,
        )

        result = loop.run("please say hi")

        assert result.halted == "answered", result
        assert result.final == "Hello!", result.final
        assert result.plan == ["greet the user", "stop"], result.plan
        assert result.session_id, "session id should be set"
        print(f"OK: loop answered, plan={result.plan}, sid={result.session_id}")

        # Verify Planner's plan was injected into the system prompt of the main LLM.
        first_call = main_llm.calls[0]
        assert first_call[0].role == "system"
        assert "## Plan (advisory)" in first_call[0].content
        assert "greet the user" in first_call[0].content
        print("OK: planner output injected into system prompt")

        # Verify SessionStore has start/plan/done events.
        sess = sessions.load(result.session_id)
        events = [e["event"] for e in sess.get("events", [])]
        assert "start" in events and "plan" in events and "done" in events, events
        print(f"OK: session events recorded: {events}")

    # ---- CLI wiring smoke (--dry-run path; no network) ----
    with tempfile.TemporaryDirectory() as tmp:
        from agent.cli import CLI

        # Minimal repo layout the CLI expects.
        repo = Path(tmp)
        (repo / "prompts").mkdir(parents=True, exist_ok=True)
        (repo / "prompts" / "system.md").write_text("you are an agent", encoding="utf-8")
        (repo / "prompts" / "planner.md").write_text("plan things", encoding="utf-8")

        argv = [
            "--cwd", str(repo),
            "--provider", "local",
            "--planner",
            "--mode", "read_only",
            "--no-cache",
            "--no-redact",
            "--dry-run",
            "say hi",
        ]
        cli = CLI(argv)
        cfg = cli._load_config()
        cli._apply_overrides(cfg)
        ctx = cli._build(cfg)
        assert ctx["planner"] is not None, "planner should be wired with --planner"
        assert ctx["mcp"]["enabled"] is False, "mcp disabled by default"
        print("OK: CLI built planner + default no-mcp")

        # Now exercise --mcp + --provider router branches.
        argv2 = [
            "--cwd", str(repo),
            "--provider", "router",
            "--router-prefer", "free",
            "--stream",
            "--mcp", "fs=echo hello",
            "--mode", "read_only",
            "--no-cache",
            "--no-redact",
            "--dry-run",
            "noop",
        ]
        cli2 = CLI(argv2)
        cfg2 = cli2._load_config()
        cli2._apply_overrides(cfg2)
        ctx2 = cli2._build(cfg2)
        # mcp_registry is set even if discover_tools fails (skeleton McpClient raises).
        assert ctx2["mcp_registry"] is not None, "mcp_registry should be built with --mcp"
        assert ctx2["mcp"]["enabled"] is True, ctx2["mcp"]
        # router + stream put ModelRouter and StreamingLLM into the chain.
        # Walk inner chain via private attrs to confirm.
        chain = []
        node = ctx2["llm"]
        for _ in range(10):
            chain.append(type(node).__name__)
            inner = getattr(node, "_inner", None) or getattr(node, "_llm", None) \
                    or getattr(node, "_free", None)
            if inner is None or inner is node:
                break
            node = inner
        assert "StreamingLLM" in chain, chain
        assert "ModelRouter" in chain, chain
        print(f"OK: LLM chain has StreamingLLM + ModelRouter -> {chain}")

    print("\nAll DI/CLI wiring checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
