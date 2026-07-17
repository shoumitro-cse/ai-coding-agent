"""Tests for Stage A/B rewires:

* Step  9: ``WriteFileTool``/``ApplyPatchTool`` invoke ``on_change`` after success.
* Step 11: ``AgentLoop`` calls ``ContextBudget.pack`` so the system prompt is
  always present and oversized history is trimmed.
* Step 12: ``AgentLoop`` persists user/assistant turns into ``ConversationMemory``.
"""
from __future__ import annotations

import json
from pathlib import Path

from agent.core.budget import ContextBudget
from agent.core.loop import AgentLoop
from agent.llm.base import LLMClient, LLMResponse, Message, ToolCall
from agent.memory.conversation import ConversationMemory
from agent.patch.apply import PatchApplier
from agent.safety.gate import SafetyGate
from agent.safety.ignore import IgnoreMatcher
from agent.safety.permissions import Mode, PermissionPolicy
from agent.tools.apply_patch import ApplyPatchTool
from agent.tools.base import Tool, ToolResult
from agent.tools.registry import ToolRegistry
from agent.tools.write_file import WriteFileTool


# ---------- shared helpers ----------

class _ScriptedLLM(LLMClient):
    """Returns a fixed sequence of LLMResponses on successive ``chat`` calls."""

    def __init__(self, script: list[LLMResponse]) -> None:
        self._script = list(script)
        self.seen:   list[list[Message]] = []

    def chat(self, messages, *, tools=None, temperature=0.2, max_tokens=1024) -> LLMResponse:
        self.seen.append(list(messages))
        return self._script.pop(0)


def _gate(repo: Path) -> SafetyGate:
    return SafetyGate(
        PermissionPolicy(mode=Mode("edit")),
        IgnoreMatcher.from_file(repo / ".agentignore"),
        repo,
    )


# ---------- Step  9 rewire ----------

def test_write_file_invokes_on_change(tmp_path: Path) -> None:
    applier = PatchApplier(tmp_path, tmp_path / ".bak")
    seen: list[list[str]] = []
    tool = WriteFileTool(applier, _gate(tmp_path), repo_root=tmp_path,
                         on_change=lambda paths: seen.append(paths))
    res = tool.run(path="hello.py", content="print('hi')\n")
    assert res.ok is True
    assert seen == [["hello.py"]]


def test_write_file_skips_on_change_when_callback_raises(tmp_path: Path) -> None:
    """A broken indexer must NOT break the write."""
    applier = PatchApplier(tmp_path, tmp_path / ".bak")
    def boom(_paths: list[str]) -> None:
        raise RuntimeError("indexer down")
    tool = WriteFileTool(applier, _gate(tmp_path), repo_root=tmp_path, on_change=boom)
    res = tool.run(path="x.py", content="x = 1\n")
    assert res.ok is True                 # write still succeeds
    assert (tmp_path / "x.py").read_text() == "x = 1\n"


def test_apply_patch_invokes_on_change(tmp_path: Path) -> None:
    """Verify the on_change hook fires after a successful diff apply.

    Uses a fake applier so the test stays hermetic (the real ``patch``
    binary needs scratch space in /tmp).
    """
    class _FakeApplier:
        def apply_diff(self, diff_text: str):
            from agent.patch.apply import ApplyResult
            return ApplyResult(True, ["a.txt"])

    seen: list[list[str]] = []
    tool = ApplyPatchTool(_FakeApplier(), on_change=lambda paths: seen.append(paths))
    res = tool.run(diff="--- a/a.txt\n+++ b/a.txt\n@@ -1 +1 @@\n-x\n+y\n")
    assert res.ok is True
    assert seen == [["a.txt"]]


def test_apply_patch_skips_on_change_on_failure(tmp_path: Path) -> None:
    class _FailingApplier:
        def apply_diff(self, diff_text: str):
            from agent.patch.apply import ApplyResult
            return ApplyResult(False, error="bad hunk")

    seen: list[list[str]] = []
    tool = ApplyPatchTool(_FailingApplier(), on_change=lambda paths: seen.append(paths))
    res = tool.run(diff="garbage")
    assert res.ok is False
    assert seen == []                  # no callback on failure


# ---------- Step 11 + 12 wiring ----------

class _NoopTool(Tool):
    name = "noop"
    schema = {"type": "object", "properties": {}, "required": []}
    def run(self) -> ToolResult: return ToolResult(ok=True, data="ok")


class _RawMcpTool(Tool):
    name = "knowverse.pred_analysis_query_response"
    schema = {"type": "object", "properties": {}, "required": []}

    def run(self) -> ToolResult:
        return ToolResult(
            ok=True,
            data={"echo": "hello"},
            meta={
                "mcp": {
                    "content": [{"type": "text", "text": "just summary"}],
                    "text": "just summary",
                    "structuredContent": {"echo": "hello"},
                    "isError": False,
                }
            },
        )


def test_loop_packs_with_budget_keeps_system_first(tmp_path: Path) -> None:
    llm = _ScriptedLLM([LLMResponse(content="done")])
    reg = ToolRegistry([_NoopTool()])
    mem = ConversationMemory(tmp_path / "conv.jsonl")
    budget = ContextBudget(max_tokens=2_000, reserve=200)
    loop = AgentLoop(llm, reg, "SYS", max_steps=2, memory=mem, budget=budget)
    out = loop.run("hi")
    assert out.halted == "answered"
    # First and only chat() call: system must be the first message.
    msgs = llm.seen[0]
    assert msgs[0].role == "system"
    assert msgs[0].content.startswith("SYS")
    assert "Universal file-edit rules" in msgs[0].content


def test_loop_persists_turns_to_conversation_memory(tmp_path: Path) -> None:
    llm = _ScriptedLLM([LLMResponse(content="bye")])
    reg = ToolRegistry([_NoopTool()])
    mem = ConversationMemory(tmp_path / "conv.jsonl")
    loop = AgentLoop(llm, reg, "SYS", max_steps=2, memory=mem)
    loop.run("hello")
    rows = mem.recent()
    roles = [m.role for m in rows]
    assert roles == ["user", "assistant"]
    assert rows[0].content == "hello"
    assert rows[1].content == "bye"


def test_loop_persists_tool_turns(tmp_path: Path) -> None:
    llm = _ScriptedLLM([
        LLMResponse(content="", tool_calls=[ToolCall(id="t1", name="noop", arguments={})]),
        LLMResponse(content="final"),
    ])
    reg = ToolRegistry([_NoopTool()])
    mem = ConversationMemory(tmp_path / "conv.jsonl")
    loop = AgentLoop(llm, reg, "SYS", max_steps=4, memory=mem)
    loop.run("go")
    roles = [m.role for m in mem.recent()]
    assert roles == ["user", "assistant", "tool", "assistant"]


def test_loop_preserves_raw_mcp_json_in_tool_turn(tmp_path: Path) -> None:
    llm = _ScriptedLLM([
        LLMResponse(content="", tool_calls=[ToolCall(id="t1", name="knowverse.pred_analysis_query_response", arguments={})]),
        LLMResponse(content="final"),
    ])
    reg = ToolRegistry([_RawMcpTool()])
    loop = AgentLoop(llm, reg, "SYS", max_steps=4)
    loop.run("go")
    tool_msg = next(m for m in llm.seen[1] if m.role == "tool")
    payload = json.loads(tool_msg.content)
    assert payload["structuredContent"] == {"echo": "hello"}
    assert payload["text"] == "just summary"


def test_loop_budget_drops_oldest_history_under_pressure(tmp_path: Path) -> None:
    # Tiny budget + scripted second turn so we can inspect the second pack.
    llm = _ScriptedLLM([
        LLMResponse(content="", tool_calls=[ToolCall(id="t1", name="noop", arguments={})]),
        LLMResponse(content="ok"),
    ])
    reg = ToolRegistry([_NoopTool()])
    big_user = "x" * 10_000        # ~2_500 tokens via /4 estimator
    budget = ContextBudget(max_tokens=400, reserve=50)
    loop = AgentLoop(llm, reg, "SYS", max_steps=4, budget=budget)
    loop.run(big_user)
    # On the SECOND chat() call the oversized user turn should have been dropped.
    second = llm.seen[1]
    assert second[0].role == "system"
    assert all(big_user not in (m.content or "") for m in second)
