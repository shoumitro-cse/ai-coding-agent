"""Unit tests for the new wiring: Approver in WriteFileTool + TestFixOrchestrator."""
from __future__ import annotations

from pathlib import Path

from agent.core.test_fix import TestFixOrchestrator
from agent.llm.base import LLMClient, LLMResponse, Message, ToolCall
from agent.llm.redact import Redactor
from agent.llm.redacting_llm import RedactingLLM
from agent.patch.apply import PatchApplier
from agent.review.approval import Approver
from agent.safety.gate import SafetyGate
from agent.safety.ignore import IgnoreMatcher
from agent.safety.permissions import Mode, PermissionPolicy
from agent.sandbox.base import Sandbox, SandboxResult
from agent.sandbox.policy import SandboxPolicy
from agent.telemetry.logger import TelemetryLogger
from agent.tools.write_file import WriteFileTool


# ---------- WriteFileTool + Approver ----------

class _Reject(Approver):
    def approve(self, diff_text: str, summary: str = "") -> bool:
        return False


class _Accept(Approver):
    def approve(self, diff_text: str, summary: str = "") -> bool:
        return True


def _gate(root: Path) -> SafetyGate:
    return SafetyGate(PermissionPolicy(mode=Mode.EDIT), IgnoreMatcher([]), root)


def test_write_file_blocked_by_rejecting_approver(tmp_path: Path) -> None:
    applier = PatchApplier(tmp_path, tmp_path / ".bk")
    tool = WriteFileTool(applier, _gate(tmp_path), approver=_Reject(), repo_root=tmp_path)
    res = tool.run(path="hello.txt", content="hi")
    assert res.ok is False
    assert "rejected" in (res.error or "")
    assert not (tmp_path / "hello.txt").exists()


def test_write_file_passes_through_accepting_approver(tmp_path: Path) -> None:
    applier = PatchApplier(tmp_path, tmp_path / ".bk")
    tool = WriteFileTool(applier, _gate(tmp_path), approver=_Accept(), repo_root=tmp_path)
    res = tool.run(path="hello.txt", content="hi")
    assert res.ok is True
    assert (tmp_path / "hello.txt").read_text() == "hi"


# ---------- TestFixOrchestrator ----------

class _StubSandbox(Sandbox):
    """Sandbox that returns a scripted sequence of results, one per exec call."""

    def __init__(self, results: list[SandboxResult]) -> None:
        super().__init__(SandboxPolicy())
        self._results = results
        self.calls = 0

    def exec(self, argv, *, timeout_sec=None, cwd=None, env=None) -> SandboxResult:
        r = self._results[min(self.calls, len(self._results) - 1)]
        self.calls += 1
        return r


class _StubLoop:
    def __init__(self) -> None:
        self.tasks: list[str] = []

    def run(self, task: str):
        self.tasks.append(task)
        return None


def test_orchestrator_short_circuits_when_tests_pass(tmp_path: Path) -> None:
    sb = _StubSandbox([SandboxResult(0, "passed", "")])
    loop = _StubLoop()
    orch = TestFixOrchestrator(loop=loop, sandbox=sb,                  # type: ignore[arg-type]
                               telemetry=TelemetryLogger(tmp_path / "t.jsonl"),
                               max_retries=3)
    out = orch.run([])
    assert out.passed is True
    assert out.attempts == 1
    assert loop.tasks == []


def test_orchestrator_invokes_loop_then_succeeds(tmp_path: Path) -> None:
    sb = _StubSandbox([
        SandboxResult(1, "FAILED test_x", "boom"),
        SandboxResult(0, "passed", ""),
    ])
    loop = _StubLoop()
    orch = TestFixOrchestrator(loop=loop, sandbox=sb,                  # type: ignore[arg-type]
                               telemetry=TelemetryLogger(tmp_path / "t.jsonl"),
                               max_retries=3)
    out = orch.run([])
    assert out.passed is True
    assert out.attempts == 2
    assert len(loop.tasks) == 1
    assert "FAILED test_x" in loop.tasks[0]


def test_orchestrator_gives_up_after_max_retries(tmp_path: Path) -> None:
    sb = _StubSandbox([SandboxResult(1, "still failing", "")] * 5)
    loop = _StubLoop()
    orch = TestFixOrchestrator(loop=loop, sandbox=sb,                  # type: ignore[arg-type]
                               telemetry=TelemetryLogger(tmp_path / "t.jsonl"),
                               max_retries=3)
    out = orch.run([])
    assert out.passed is False
    assert out.attempts == 3
    assert len(loop.tasks) == 2          # called between attempts 1->2 and 2->3


# ---------- RedactingLLM preserves tool_calls (regression) ----------

class _CapturingLLM(LLMClient):
    def __init__(self) -> None:
        self.seen: list[Message] = []

    def chat(self, messages, *, tools=None, temperature=0.2, max_tokens=1024) -> LLMResponse:
        self.seen = list(messages)
        return LLMResponse(content="ok")


def test_redacting_llm_preserves_tool_calls() -> None:
    """If RedactingLLM strips assistant.tool_calls, Anthropic 400s on the next turn."""
    inner = _CapturingLLM()
    rl = RedactingLLM(inner, Redactor())
    tc = ToolCall(id="toolu_1", name="read_file", arguments={"path": "x"})
    msgs = [
        Message("user", "hi"),
        Message("assistant", "", tool_calls=[tc]),
        Message("tool", "file contents", name="read_file", tool_call_id="toolu_1"),
    ]
    rl.chat(msgs)
    assert inner.seen[1].tool_calls and inner.seen[1].tool_calls[0].id == "toolu_1"
    assert inner.seen[2].tool_call_id == "toolu_1"
