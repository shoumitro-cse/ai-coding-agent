"""Tests for Stage C/D additions: StreamingLLM fallback, ModelRouter policy,
RepoLock + SessionStore wiring sanity, and the eval harness."""
from __future__ import annotations

from pathlib import Path

import pytest

from agent.llm.base import LLMClient, LLMResponse, Message, ToolCall
from agent.llm.routing import ModelRouter
from agent.llm.streaming import StreamingLLM
from agent.memory.lock import RepoLock
from agent.memory.session import SessionStore
from evals.report import Report
from evals.runner import EvalRunner
from evals.task import EvalTask


# ---------------- helpers ----------------

class _StubLLM(LLMClient):
    def __init__(self, tag: str) -> None:
        self.tag   = tag
        self.calls = 0

    def chat(self, messages, *, tools=None, temperature=0.2, max_tokens=1024) -> LLMResponse:
        self.calls += 1
        return LLMResponse(content=self.tag, model=self.tag)


# ---------------- StreamingLLM (Step 15) ----------------

def test_streaming_llm_chat_passthrough() -> None:
    inner = _StubLLM("base")
    sl = StreamingLLM(inner)
    resp = sl.chat([Message("user", "hi")])
    assert resp.content == "base"
    assert sl.supports_stream is False  # base ABC has no stream()


def test_streaming_llm_stream_falls_back_to_chat() -> None:
    sl = StreamingLLM(_StubLLM("base"))
    chunks = list(sl.stream([Message("user", "hi")]))
    assert chunks == ["base"]


def test_streaming_llm_uses_real_stream_when_available() -> None:
    class _StreamingInner(_StubLLM):
        def stream(self, messages, **kw):
            yield "a"; yield "b"
    sl = StreamingLLM(_StreamingInner("x"))
    assert sl.supports_stream is True
    assert list(sl.stream([Message("user", "hi")])) == ["a", "b"]


# ---------------- ModelRouter (Step 19) ----------------

def test_router_prefer_free_ignores_paid() -> None:
    free, paid = _StubLLM("free"), _StubLLM("paid")
    r = ModelRouter(free, paid, prefer="free")
    r.chat([Message("user", "x" * 10_000)])
    assert free.calls == 1 and paid.calls == 0


def test_router_prefer_paid_uses_paid() -> None:
    free, paid = _StubLLM("free"), _StubLLM("paid")
    r = ModelRouter(free, paid, prefer="paid")
    r.chat([Message("user", "tiny")])
    assert paid.calls == 1 and free.calls == 0


def test_router_paid_none_falls_back_to_free() -> None:
    free = _StubLLM("free")
    r = ModelRouter(free, None, prefer="paid")
    r.chat([Message("user", "x")])
    assert free.calls == 1


def test_router_auto_escalates_on_long_input() -> None:
    free, paid = _StubLLM("free"), _StubLLM("paid")
    r = ModelRouter(free, paid, prefer="auto", escalate_chars=100)
    r.chat([Message("user", "tiny")])
    r.chat([Message("user", "z" * 200)])
    assert free.calls == 1 and paid.calls == 1


def test_router_auto_escalates_on_tool_calls() -> None:
    free, paid = _StubLLM("free"), _StubLLM("paid")
    r = ModelRouter(free, paid, prefer="auto", escalate_chars=10**9)
    msgs = [Message("assistant", "", tool_calls=[ToolCall("id1", "read_file", {})])]
    r.chat(msgs)
    assert paid.calls == 1


# ---------------- RepoLock + SessionStore (Step 22) ----------------

def test_repo_lock_excludes_second_holder(tmp_path: Path) -> None:
    p = tmp_path / "repo.lock"
    a, b = RepoLock(p), RepoLock(p)
    assert a.acquire() is True
    assert b.acquire() is False
    a.release()
    assert b.acquire() is True
    b.release()


def test_session_store_round_trip(tmp_path: Path) -> None:
    s = SessionStore(tmp_path / "sessions")
    sid = s.new()
    s.append(sid, {"event": "start", "task": "t"})
    s.append(sid, {"event": "done", "steps": 3})
    data = s.load(sid)
    assert data["sid"] == sid
    assert len(data["events"]) == 2
    assert data["events"][1]["steps"] == 3


# ---------------- Eval harness (Step 17) ----------------

class _LoopResult:
    def __init__(self, final="", steps=1, tool_log=None, halted="answered") -> None:
        self.final, self.steps  = final, steps
        self.tool_log, self.halted = tool_log or [], halted


class _FakeLoop:
    """Pretends to be an AgentLoop. Writes the file the task expects."""

    def __init__(self, ws: Path, target: str, content: str) -> None:
        self._ws, self._target, self._content = ws, target, content

    def run(self, prompt: str) -> _LoopResult:
        (self._ws / self._target).write_text(self._content)
        return _LoopResult(final=f"wrote {self._target}", steps=2,
                            tool_log=[{"step": 1, "tool": "write_file", "ok": True}])


def test_eval_grade_full_pass(tmp_path: Path) -> None:
    task = EvalTask(
        id="t1", prompt="create hello.py",
        expected={
            "files_exist":         ["hello.py"],
            "file_contains":       {"hello.py": "print"},
            "transcript_contains": ["wrote hello.py"],
            "halted":              "answered",
            "max_steps":           5,
        },
    )
    runner = EvalRunner(
        tasks=[task],
        agent_factory=lambda ws: _FakeLoop(ws, "hello.py", "print('hi')\n"),
        workspace_root=tmp_path / "ws",
    )
    out = runner.run_all()
    assert out["n"] == 1 and out["passed"] == 1
    assert out["pass_rate"] == 1.0


def test_eval_grade_partial_fail(tmp_path: Path) -> None:
    task = EvalTask(
        id="t2", prompt="x",
        expected={"files_exist": ["nope.py"], "halted": "answered"},
    )
    runner = EvalRunner(
        tasks=[task],
        agent_factory=lambda ws: _FakeLoop(ws, "other.py", "x"),
        workspace_root=tmp_path / "ws",
    )
    out = runner.run_all()
    assert 0.0 < out["outcomes"][0]["score"] < 1.0   # halted ok, file missing
    assert out["passed"] == 0


def test_eval_runner_handles_factory_error(tmp_path: Path) -> None:
    def bad_factory(_ws: Path):
        raise RuntimeError("boom")
    runner = EvalRunner([EvalTask(id="t3", prompt="x")], bad_factory, tmp_path)
    out = runner.run_all()
    assert out["outcomes"][0]["halted"] == "error"
    assert "boom" in (out["outcomes"][0]["error"] or "")


def test_report_writes_json_and_markdown(tmp_path: Path) -> None:
    rep = Report(tmp_path / "out")
    p = rep.write("run1", {
        "n": 1, "passed": 1, "pass_rate": 1.0, "avg_score": 1.0,
        "outcomes": [{"id": "t", "score": 1.0, "halted": "answered",
                      "steps": 2, "elapsed_s": 0.1, "error": None}],
    })
    assert p.exists()
    md = (tmp_path / "out" / "run1.md").read_text()
    assert "pass_rate" in md and "| t |" in md
