"""Tests for plan section 17 — model routing."""
from __future__ import annotations

import pytest

from agent.llm.base import LLMResponse, Message, ToolCall
from agent.llm.routing import (
    BudgetGuard,
    Classifier,
    CostMeter,
    ModelRouter,
    RoutingDecision,
    RoutingPolicy,
    RoutingTelemetry,
)


# ----- dataclasses --------------------------------------------------------
def test_routing_policy_defaults() -> None:
    p = RoutingPolicy()
    assert p.cheap_max_tokens == 2_000 and "refactor" in p.strong_keywords


def test_routing_decision_default_reason() -> None:
    d = RoutingDecision(backend="cheap")
    assert d.reason == ""


# ----- Classifier ---------------------------------------------------------
def test_classifier_default_is_cheap() -> None:
    d = Classifier(RoutingPolicy()).decide(
        [Message(role="user", content="hi")], None,
    )
    assert d.backend == "cheap"


def test_classifier_strong_on_keyword() -> None:
    d = Classifier(RoutingPolicy()).decide(
        [Message(role="user", content="please refactor my module")],
    )
    assert d.backend == "strong" and "refactor" in d.reason


def test_classifier_strong_on_tool_calls_in_history() -> None:
    msgs = [Message(role="assistant", content="",
                    tool_calls=[ToolCall(id="t", name="x", arguments={})])]
    d = Classifier(RoutingPolicy()).decide(msgs)
    assert d.backend == "strong" and "tool_calls" in d.reason


def test_classifier_strong_on_long_prompt() -> None:
    long_text = "x" * (RoutingPolicy().cheap_max_tokens * 4 + 1)
    d = Classifier(RoutingPolicy()).decide(
        [Message(role="user", content=long_text)],
    )
    assert d.backend == "strong"


def test_classifier_strong_on_multi_file() -> None:
    p = RoutingPolicy(multi_file_threshold=2)
    d = Classifier(p).decide(
        [Message(role="user", content="hi")],
        context={"files_touched": 5},
    )
    assert d.backend == "strong"


def test_classifier_supports_dict_messages() -> None:
    d = Classifier(RoutingPolicy()).decide(
        [{"role": "user", "content": "design something nice"}],
    )
    assert d.backend == "strong"


# ----- CostMeter ----------------------------------------------------------
def test_cost_meter_unknown_model_is_zero() -> None:
    assert CostMeter().estimate("anything", 1000, 1000) == 0.0


def test_cost_meter_table_lookup() -> None:
    m = CostMeter({"sonnet": {"in": 3.0, "out": 15.0}})
    # 1M in @ $3 + 1M out @ $15 = $18
    assert m.estimate("sonnet", 1_000_000, 1_000_000) == pytest.approx(18.0)


def test_cost_meter_partial_pricing() -> None:
    m = CostMeter({"x": {"in": 1.0}})  # no out price
    assert m.estimate("x", 1_000_000, 1_000_000) == pytest.approx(1.0)


# ----- BudgetGuard --------------------------------------------------------
def test_budget_guard_initial_allows_strong() -> None:
    bg = BudgetGuard(daily_usd=1.0, session_usd=0.5)
    assert bg.allow_strong() is True


def test_budget_guard_blocks_after_session_cap() -> None:
    bg = BudgetGuard(daily_usd=10.0, session_usd=0.10)
    bg.note_spend(0.20)
    assert bg.allow_strong() is False


def test_budget_guard_blocks_after_daily_cap() -> None:
    bg = BudgetGuard(daily_usd=0.05, session_usd=10.0)
    bg.note_spend(0.10)
    assert bg.allow_strong() is False


# ----- RoutingTelemetry ---------------------------------------------------
def test_routing_telemetry_records_event() -> None:
    seen: list = []
    class _Tel:
        def event(self, name, **kw):
            seen.append((name, kw))
    rt = RoutingTelemetry(_Tel())
    rt.record(RoutingDecision("strong", "test"), "m", 0.05)
    assert seen and seen[0][0] == "router.decision"
    assert seen[0][1]["backend"] == "strong"


def test_routing_telemetry_swallows_errors() -> None:
    class _Bad:
        def event(self, *a, **k): raise RuntimeError("boom")
    RoutingTelemetry(_Bad()).record(RoutingDecision("cheap"), "m", 0.0)


def test_routing_telemetry_none_is_noop() -> None:
    RoutingTelemetry(None).record(RoutingDecision("cheap"), "m", 0.0)


# ----- ModelRouter --------------------------------------------------------
class _StubLLM:
    def __init__(self, name: str = "stub", usage: dict | None = None,
                 model: str = ""):
        self.name = name
        self.usage = usage or {}
        self.calls = 0
        self.model = model

    def chat(self, messages, *, tools=None, temperature=0.2, max_tokens=1024):
        self.calls += 1
        return LLMResponse(content=self.name, usage=self.usage,
                           model=self.model or self.name)


def test_router_legacy_free_paid_ctor() -> None:
    free, paid = _StubLLM("free"), _StubLLM("paid")
    r = ModelRouter(free, paid, prefer="free")
    r.chat([Message(role="user", content="hi")])
    assert free.calls == 1 and paid.calls == 0


def test_router_legacy_prefer_paid() -> None:
    free, paid = _StubLLM("free"), _StubLLM("paid")
    r = ModelRouter(free, paid, prefer="paid")
    r.chat([Message(role="user", content="hi")])
    assert paid.calls == 1


def test_router_no_strong_falls_back_to_cheap() -> None:
    free = _StubLLM("free")
    r = ModelRouter(free, prefer="paid")
    r.chat([Message(role="user", content="hi")])
    assert free.calls == 1


def test_router_new_kw_form_with_classifier() -> None:
    cheap, strong = _StubLLM("cheap"), _StubLLM("strong")
    r = ModelRouter(cheap=cheap, strong=strong)
    r.chat([Message(role="user", content="please refactor things")])
    assert strong.calls == 1 and cheap.calls == 0


def test_router_budget_force_cheap() -> None:
    cheap, strong = _StubLLM("cheap"), _StubLLM("strong")
    bg = BudgetGuard(daily_usd=0.01, session_usd=0.01)
    bg.note_spend(1.0)  # exhaust
    r = ModelRouter(cheap=cheap, strong=strong, budget=bg)
    r.chat([Message(role="user", content="please refactor things")])
    assert cheap.calls == 1 and strong.calls == 0


def test_router_records_telemetry_decision() -> None:
    seen: list = []
    class _Tel:
        def event(self, name, **kw):
            seen.append(kw)
    cheap = _StubLLM("cheap", model="cheap-m")
    r = ModelRouter(cheap=cheap, telemetry=_Tel())
    r.chat([Message(role="user", content="hi")])
    assert seen and seen[0]["backend"] == "cheap"
    assert seen[0]["model"] == "cheap-m"


def test_router_notes_strong_spend_in_budget() -> None:
    cheap = _StubLLM("cheap")
    strong = _StubLLM("strong",
                      usage={"prompt_tokens": 1_000_000,
                             "completion_tokens": 1_000_000})
    bg = BudgetGuard(daily_usd=100.0, session_usd=100.0)
    cm = CostMeter({"strong": {"in": 1.0, "out": 1.0}})
    r = ModelRouter(cheap=cheap, strong=strong, budget=bg, cost_meter=cm)
    r.chat([Message(role="user", content="please refactor")])
    assert bg.spend_session > 0


def test_router_requires_a_cheap_client() -> None:
    with pytest.raises(TypeError):
        ModelRouter()
