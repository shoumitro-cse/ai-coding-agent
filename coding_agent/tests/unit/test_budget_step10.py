"""tests/unit/test_budget_step10.py — plan §10 unit tests.

Covers `HeuristicTokenizer`, `TiktokenTokenizer`, `MessageScorer`,
`Compactor`, plus the `ContextBudget.pack_messages` orchestrator
(legacy `pack(system, history, chunks, memory)` semantics are covered
by `test_step10_11.py`/`test_step09_12_rewire.py`).
"""
from __future__ import annotations

import pytest

from agent.budget import (
    BudgetConfig, Compactor, HeuristicTokenizer, MessageScorer, PackedContext,
    TiktokenTokenizer, Tokenizer,
)
from agent.core.budget import ContextBudget


# ============================================================================
# Tokenizer
# ============================================================================

def test_heuristic_tokenizer_basic() -> None:
    h = HeuristicTokenizer()
    assert h.count("") == 0
    assert h.count("a") == 1
    assert h.count("a" * 40) == 10                          # ~4 chars / token


def test_tiktoken_tokenizer_either_path() -> None:
    """Real tiktoken if installed, otherwise heuristic fallback — both fine."""
    t = TiktokenTokenizer("cl100k_base")
    n = t.count("hello world")
    assert isinstance(n, int) and n >= 1


def test_tokenizer_is_an_abc() -> None:
    with pytest.raises(TypeError):
        Tokenizer()                                         # type: ignore[abstract]


# ============================================================================
# MessageScorer
# ============================================================================

def test_scorer_priority_order() -> None:
    sc = MessageScorer()
    s_sys  = sc.score({"role": "system",    "content": "x"}, 0, 4)
    s_user = sc.score({"role": "user",      "content": "x"}, 0, 4)
    s_tool = sc.score({"role": "tool",      "content": "x"}, 0, 4)
    s_asst = sc.score({"role": "assistant", "content": "x"}, 0, 4)
    assert s_sys > s_tool > s_user > s_asst


def test_scorer_recency_boost() -> None:
    sc = MessageScorer()
    older  = sc.score({"role": "user", "content": "x"}, 0, 5)
    newer  = sc.score({"role": "user", "content": "x"}, 4, 5)
    assert newer > older


def test_scorer_handles_unknown_role() -> None:
    sc = MessageScorer()
    s = sc.score({"role": "weird", "content": "x"}, 0, 1)
    assert isinstance(s, float)


# ============================================================================
# Compactor
# ============================================================================

def test_compactor_no_summariser_emits_placeholder() -> None:
    c = Compactor()
    out = c.compact([{"role": "user", "content": "hello"},
                     {"role": "assistant", "content": "hi"}])
    assert out is not None
    assert out["role"] == "system"
    assert "summary of 2 earlier turns" in out["content"]
    assert "user: hello" in out["content"]


def test_compactor_empty_returns_none() -> None:
    assert Compactor().compact([]) is None


def test_compactor_uses_summariser() -> None:
    class _S:
        def summarise(self, turns):
            return f"BULLETS({len(turns)})"
    out = Compactor(_S()).compact([{"role": "user", "content": "a"}])
    assert "BULLETS(1)" in out["content"]


# ============================================================================
# ContextBudget — new orchestrator surface
# ============================================================================

def test_context_budget_cfg_construction() -> None:
    cfg = BudgetConfig(model_window=1000, output_reserve=200, safety_pad=100)
    cb = ContextBudget(cfg=cfg)
    assert cb.budget_tokens() == 700
    assert isinstance(cb.tok, HeuristicTokenizer)


def test_context_budget_legacy_construction_unchanged() -> None:
    cb = ContextBudget(max_tokens=500, reserve=50)
    assert cb.budget_tokens() == 450


def test_pack_messages_under_cap_keeps_everything() -> None:
    cb = ContextBudget(cfg=BudgetConfig(model_window=10_000,
                                         output_reserve=100,
                                         safety_pad=0))
    msgs = [{"role": "system",    "content": "you are an agent"},
            {"role": "user",      "content": "hi"},
            {"role": "assistant", "content": "hello"}]
    out = cb.pack_messages(msgs)
    assert isinstance(out, PackedContext)
    assert [m["role"] for m in out.messages] == ["system", "user", "assistant"]
    assert out.dropped == 0


def test_pack_messages_over_cap_drops_low_priority() -> None:
    """When pressed for space, oldest assistant turns evict first."""
    cfg = BudgetConfig(model_window=120, output_reserve=20, safety_pad=0)
    cb = ContextBudget(cfg=cfg)
    msgs = [
        {"role": "system",    "content": "S" * 80},        # 20 tok
        {"role": "assistant", "content": "A" * 200},        # 50 tok — old assistant
        {"role": "user",      "content": "U" * 80},         # 20 tok — recent user
        {"role": "assistant", "content": "A" * 80},         # 20 tok — recent assistant
    ]
    out = cb.pack_messages(msgs)
    roles = [m["role"] for m in out.messages]
    assert "system" in roles and "user" in roles
    assert out.dropped >= 1
    # Total kept tokens never exceed cap.
    assert out.used_tokens <= cb.budget_tokens()


def test_pack_messages_invokes_compactor_on_drop() -> None:
    cfg = BudgetConfig(model_window=100, output_reserve=0, safety_pad=0)
    cb = ContextBudget(cfg=cfg, compactor=Compactor())
    msgs = [
        {"role": "system",    "content": "S" * 40},          # 10 tok
        {"role": "assistant", "content": "A" * 800},         # 200 tok — must drop
        {"role": "user",      "content": "U" * 40},          # 10 tok
    ]
    out = cb.pack_messages(msgs)
    # First message after compaction is the rolling summary.
    assert out.messages[0]["role"] == "system"
    assert "summary of" in out.messages[0]["content"]
    assert out.dropped >= 1


def test_pack_messages_empty_input() -> None:
    out = ContextBudget(cfg=BudgetConfig()).pack_messages([])
    assert out.messages == [] and out.used_tokens == 0 and out.dropped == 0


def test_pack_messages_extras_are_included() -> None:
    cb = ContextBudget(cfg=BudgetConfig(model_window=10_000,
                                         output_reserve=0,
                                         safety_pad=0))
    out = cb.pack_messages(
        [{"role": "system", "content": "sys"}],
        extras=[{"role": "user", "content": "extra task"}],
    )
    contents = [m["content"] for m in out.messages]
    assert "extra task" in contents
