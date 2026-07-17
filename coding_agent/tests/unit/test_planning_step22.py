"""Tests for plan section 22 — planning."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from agent.core.planner import (
    Plan, PlanExecutor, Planner, PlanValidator, SubTask,
)
from agent.llm.base import LLMClient, Message


# ----- helpers ------------------------------------------------------------
class FakeLLM(LLMClient):
    def __init__(self, content: str) -> None:
        self._content = content
        self.calls: list[Any] = []

    def chat(self, messages, **kwargs):  # type: ignore[override]
        self.calls.append((messages, kwargs))
        @dataclass
        class _R:
            content: str
        return _R(content=self._content)


# ----- SubTask / Plan dataclasses ----------------------------------------
def test_subtask_defaults() -> None:
    s = SubTask(id="a", title="t")
    assert s.files_touched == [] and s.blocking == []


def test_plan_legacy_steps_back_compat() -> None:
    p = Plan(goal="g", steps=["one", "two"])
    assert len(p.subtasks) == 2
    assert p.subtasks[0].title == "one"
    assert p.id


def test_plan_subtasks_populate_steps() -> None:
    p = Plan(task="t", subtasks=[SubTask(id="a", title="A"), SubTask(id="b", title="B")])
    assert p.steps == ["A", "B"] and p.goal == "t"


# ----- PlanValidator -----------------------------------------------------
def test_validator_empty_plan_errors() -> None:
    assert "no sub-tasks" in PlanValidator().validate(Plan(task="x"))[0]


def test_validator_unknown_dep() -> None:
    p = Plan(subtasks=[SubTask(id="a", title="A", blocking=["zzz"])])
    errs = PlanValidator().validate(p)
    assert any("unknown dep" in e for e in errs)


def test_validator_cycle_detected() -> None:
    p = Plan(subtasks=[
        SubTask(id="a", title="A", blocking=["b"]),
        SubTask(id="b", title="B", blocking=["a"]),
    ])
    errs = PlanValidator().validate(p)
    assert any("cycle" in e for e in errs)


def test_validator_topological_sort_respects_blocking() -> None:
    p = Plan(subtasks=[
        SubTask(id="b", title="B", blocking=["a"]),
        SubTask(id="a", title="A"),
    ])
    order = [s.id for s in PlanValidator().topological_sort(p)]
    assert order.index("a") < order.index("b")


def test_validator_duplicate_ids() -> None:
    p = Plan(subtasks=[SubTask(id="a", title="A"), SubTask(id="a", title="B")])
    errs = PlanValidator().validate(p)
    assert any("duplicate" in e for e in errs)


# ----- PlanExecutor ------------------------------------------------------
class _FakeAgent:
    def __init__(self, ok: bool = True) -> None:
        self.ok = ok
        self.runs: list[str] = []

    def run(self, task: str) -> dict:
        self.runs.append(task)
        return {"success": self.ok}


def test_executor_runs_in_topo_order() -> None:
    last: dict[str, int] = {"i": 0}
    counters: dict[str, int] = {}

    def factory():
        agent = _FakeAgent(ok=True)
        def _run(task: str, _orig=agent.run):
            last["i"] += 1
            counters[task] = last["i"]
            return _orig(task)
        agent.run = _run  # type: ignore[assignment]
        return agent

    p = Plan(subtasks=[
        SubTask(id="b", title="B", blocking=["a"]),
        SubTask(id="a", title="A"),
    ])
    ex = PlanExecutor(factory)
    assert ex.execute(p) is True
    assert counters["A"] < counters["B"]
    assert ex.completed == ["a", "b"]


def test_executor_aborts_on_failure() -> None:
    calls = {"n": 0}
    def factory():
        calls["n"] += 1
        return _FakeAgent(ok=(calls["n"] == 1))
    p = Plan(subtasks=[
        SubTask(id="a", title="A"),
        SubTask(id="b", title="B"),
    ])
    ex = PlanExecutor(factory)
    assert ex.execute(p) is False
    assert ex.failed_at == "b"
    assert ex.completed == ["a"]


def test_executor_validation_failure_returns_false() -> None:
    p = Plan(subtasks=[SubTask(id="a", title="A", blocking=["x"])])
    ex = PlanExecutor(lambda: _FakeAgent())
    assert ex.execute(p) is False
    assert ex.failed_at == "validation"


# ----- Planner -----------------------------------------------------------
def test_planner_parses_subtasks_json() -> None:
    raw = '{"goal":"add OAuth","subtasks":[{"id":"a","title":"schema"},{"id":"b","title":"route","blocking":["a"]}]}'
    p = Planner(FakeLLM(raw)).make_plan("add OAuth")
    assert p.goal == "add OAuth"
    assert [s.id for s in p.subtasks] == ["a", "b"]


def test_planner_parses_legacy_steps_json() -> None:
    raw = '{"goal":"x","steps":["one","two"]}'
    p = Planner(FakeLLM(raw)).make_plan("x")
    assert p.steps == ["one", "two"]


def test_planner_falls_back_to_single_step() -> None:
    p = Planner(FakeLLM("not json at all")).make_plan("do thing")
    assert p.steps == ["do thing"]


def test_planner_decompose_alias() -> None:
    p = Planner(FakeLLM('{"steps":["x"]}'))
    assert p.decompose("t").steps == ["x"]


def test_planner_swallows_llm_exception() -> None:
    class _Boom(LLMClient):
        def chat(self, *a, **kw): raise RuntimeError("nope")
    p = Planner(_Boom()).make_plan("a")
    assert p.steps == ["a"]


def test_planner_uses_default_prompt_when_none() -> None:
    llm = FakeLLM('{"steps":["a"]}')
    Planner(llm).make_plan("x")
    msgs = llm.calls[0][0]
    assert msgs[0].role == "system"
    assert "JSON" in msgs[0].content


def test_planner_custom_prompt_passed_through() -> None:
    llm = FakeLLM('{"steps":["a"]}')
    Planner(llm, "MY PROMPT").make_plan("x")
    assert llm.calls[0][0][0].content == "MY PROMPT"
