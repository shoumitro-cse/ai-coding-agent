"""tests/unit/test_memory_step6.py — plan §6 unit tests.

Covers `Turn`, `MemoryConfig`, `ShortTermMemory`, `Summariser`,
`EpisodicMemory`, `FactStore`, plus the orchestrator surface of
`ConversationMemory` (legacy JSONL behaviour is covered by the
existing `test_step09_12_rewire.py` suite).
"""
from __future__ import annotations

import time
from pathlib import Path

import pytest

from agent.llm.base import LLMResponse, Message
from agent.memory import (
    ConversationMemory, EpisodicMemory, FactStore, MemoryConfig,
    ShortTermMemory, Summariser, Turn,
)


# ============================================================================
# fixtures
# ============================================================================

class _ScriptedLLM:
    """Tiny LLM stub: returns canned LLMResponses, records inputs."""

    def __init__(self, replies: list[str] | None = None,
                 raise_on_chat: bool = False) -> None:
        self._replies = list(replies or ["mock summary bullets"])
        self.calls: list[list[Message]] = []
        self._raise = raise_on_chat

    def chat(self, messages, **kw):                         # noqa: ANN001, D401
        self.calls.append(list(messages))
        if self._raise:
            raise RuntimeError("llm down")
        text = self._replies.pop(0) if self._replies else ""
        return LLMResponse(content=text)


class _FakeEmbedder:
    """Hash-based embedder so tests don't need fastembed."""
    dimension = 8

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for t in texts:
            v = [0.0] * self.dimension
            for i, ch in enumerate((t or "").encode("utf-8")):
                v[i % self.dimension] += float(ch)
            n = sum(x * x for x in v) ** 0.5 or 1.0
            out.append([x / n for x in v])
        return out


class _StubStore:
    """Minimal VectorStore: dot-product over an in-memory list."""

    def __init__(self) -> None:
        self.rows: list[tuple[str, list[float], dict]] = []

    def add(self, ids, vectors, metas=None) -> None:
        metas = metas or [{} for _ in ids]
        for i, v, m in zip(ids, vectors, metas):
            self.rows.append((str(i), list(v), dict(m)))

    def search(self, vector, k=20):
        scored = [(rid, sum(a * b for a, b in zip(vector, v)))
                  for rid, v, _ in self.rows]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[: int(k)]

    def __len__(self) -> int:
        return len(self.rows)


# ============================================================================
# Turn / MemoryConfig
# ============================================================================

def test_turn_defaults() -> None:
    t = Turn(role="user", content="hi")
    assert t.role == "user" and t.content == "hi"
    assert t.tool is None
    assert isinstance(t.ts, float) and t.ts > 0


def test_memory_config_defaults() -> None:
    c = MemoryConfig()
    assert c.short_window == 12
    assert c.summary_every == 8
    assert c.episodic_top_k == 5
    assert c.db_path.endswith("memory.sqlite")


# ============================================================================
# ShortTermMemory
# ============================================================================

def test_short_term_append_and_recent_chronological(tmp_path: Path) -> None:
    s = ShortTermMemory(tmp_path / "m.sqlite", window=10)
    for i in range(5):
        s.append(Turn(role="user", content=f"msg{i}", ts=i + 1))
    rows = s.recent()
    assert [r.content for r in rows] == [f"msg{i}" for i in range(5)]
    assert len(s) == 5


def test_short_term_window_prunes_oldest(tmp_path: Path) -> None:
    s = ShortTermMemory(tmp_path / "m.sqlite", window=3)
    for i in range(7):
        s.append(Turn(role="user", content=f"m{i}", ts=i))
    assert len(s) == 3
    # Most-recent 3 retained, in chronological order.
    assert [r.content for r in s.recent()] == ["m4", "m5", "m6"]


def test_short_term_recent_n_overrides_window(tmp_path: Path) -> None:
    s = ShortTermMemory(tmp_path / "m.sqlite", window=10)
    for i in range(5):
        s.append(Turn(role="user", content=f"m{i}", ts=i))
    rows = s.recent(n=2)
    assert [r.content for r in rows] == ["m3", "m4"]


def test_short_term_clear_resets(tmp_path: Path) -> None:
    s = ShortTermMemory(tmp_path / "m.sqlite", window=10)
    s.append(Turn(role="user", content="x"))
    s.clear()
    assert len(s) == 0
    assert s.recent() == []


def test_short_term_persists_across_instances(tmp_path: Path) -> None:
    p = tmp_path / "m.sqlite"
    a = ShortTermMemory(p, window=10)
    a.append(Turn(role="user", content="hi"))
    a.close()
    b = ShortTermMemory(p, window=10)
    assert [r.content for r in b.recent()] == ["hi"]


# ============================================================================
# FactStore
# ============================================================================

def test_fact_store_set_get_overwrite(tmp_path: Path) -> None:
    fs = FactStore(tmp_path / "m.sqlite")
    fs.set("indent", "4-space")
    assert fs.get("indent") == "4-space"
    fs.set("indent", "tabs")
    assert fs.get("indent") == "tabs"


def test_fact_store_get_default(tmp_path: Path) -> None:
    fs = FactStore(tmp_path / "m.sqlite")
    assert fs.get("missing") is None
    assert fs.get("missing", "fallback") == "fallback"


def test_fact_store_get_all_sorted(tmp_path: Path) -> None:
    fs = FactStore(tmp_path / "m.sqlite")
    fs.set("b", "2")
    fs.set("a", "1")
    fs.set("c", "3")
    assert list(fs.get_all().items()) == [("a", "1"), ("b", "2"), ("c", "3")]


def test_fact_store_delete(tmp_path: Path) -> None:
    fs = FactStore(tmp_path / "m.sqlite")
    fs.set("k", "v")
    fs.delete("k")
    assert fs.get("k") is None
    assert len(fs) == 0


# ============================================================================
# Summariser
# ============================================================================

def test_summariser_passes_turns_through(tmp_path: Path) -> None:
    llm = _ScriptedLLM(["- bullet one\n- bullet two"])
    s = Summariser(llm)
    out = s.summarise([Turn(role="user", content="hi"),
                        Turn(role="assistant", content="hello")])
    assert "bullet one" in out
    # System + user message both passed.
    assert llm.calls and llm.calls[0][0].role == "system"
    assert "hi" in llm.calls[0][1].content
    assert "hello" in llm.calls[0][1].content


def test_summariser_empty_returns_empty() -> None:
    llm = _ScriptedLLM(["IGNORED"])
    assert Summariser(llm).summarise([]) == ""
    assert llm.calls == []                                  # didn't even call


def test_summariser_swallows_llm_errors() -> None:
    """LLM failure must NOT crash the agent loop."""
    s = Summariser(_ScriptedLLM(raise_on_chat=True))
    out = s.summarise([Turn(role="user", content="x")])
    assert out.startswith("[summary failed:")


def test_summariser_truncates_long_turn(tmp_path: Path) -> None:
    llm = _ScriptedLLM(["ok"])
    long_text = "y" * 5000
    Summariser(llm).summarise([Turn(role="user", content=long_text)])
    # Body string sent to the LLM caps each turn at 800 chars + ellipsis.
    sent = llm.calls[0][1].content
    assert "y" * 5000 not in sent
    assert "…" in sent


# ============================================================================
# EpisodicMemory
# ============================================================================

def test_episodic_remember_and_recall() -> None:
    em = EpisodicMemory(_StubStore(), _FakeEmbedder())
    em.remember(Turn(role="assistant", content="patched the parser"))
    em.remember(Turn(role="assistant", content="ran pytest, all green"))
    em.remember(Turn(role="tool",      content="tests pass: 42/42",
                      tool="run_shell"))
    hits = em.recall("test results", k=2)
    assert len(hits) >= 1
    assert any("pytest" in h.content or "tests" in h.content for h in hits)


def test_episodic_disabled_when_store_or_embedder_missing() -> None:
    """If either dep is missing, remember/recall must noop, never raise."""
    em = EpisodicMemory(None, _FakeEmbedder())
    assert em.remember(Turn(role="assistant", content="hi")) is None
    assert em.recall("anything") == []
    em2 = EpisodicMemory(_StubStore(), None)
    assert em2.remember(Turn(role="assistant", content="hi")) is None
    assert em2.recall("anything") == []


def test_episodic_skips_empty_content() -> None:
    em = EpisodicMemory(_StubStore(), _FakeEmbedder())
    assert em.remember(Turn(role="assistant", content="")) is None
    assert em.remember(Turn(role="assistant", content="   ")) is None


def test_episodic_swallows_embedder_failures() -> None:
    class _BadEmbedder:
        dimension = 8
        def embed(self, _): raise RuntimeError("nope")
    em = EpisodicMemory(_StubStore(), _BadEmbedder())
    assert em.remember(Turn(role="assistant", content="hi")) is None
    assert em.recall("hi") == []


# ============================================================================
# ConversationMemory — orchestrator mode
# ============================================================================

def test_conv_memory_orchestrator_append_turn(tmp_path: Path) -> None:
    cfg = MemoryConfig(db_path=str(tmp_path / "m.sqlite"),
                       short_window=4, summary_every=99)
    cm = ConversationMemory(cfg=cfg)
    cm.append(Turn(role="user", content="hello"))
    cm.append(Turn(role="assistant", content="hi"))
    rows = cm.recent()
    assert [r.role for r in rows] == ["user", "assistant"]


def test_conv_memory_orchestrator_accepts_message(tmp_path: Path) -> None:
    """Orchestrator-mode append() also accepts the legacy Message type."""
    cfg = MemoryConfig(db_path=str(tmp_path / "m.sqlite"), summary_every=99)
    cm = ConversationMemory(cfg=cfg)
    cm.append(Message(role="user", content="hi"))
    rows = cm.recent()
    assert rows and rows[0].role == "user" and rows[0].content == "hi"


def test_conv_memory_context_for_includes_facts_and_history(tmp_path: Path) -> None:
    cfg = MemoryConfig(db_path=str(tmp_path / "m.sqlite"),
                       short_window=4, summary_every=99,
                       episodic_top_k=2)
    cm = ConversationMemory(
        cfg=cfg, store=_StubStore(), embedder=_FakeEmbedder(),
        llm=_ScriptedLLM(["sum"]),
    )
    cm.facts.set("indent", "4-space")
    cm.append(Turn(role="user", content="reformat foo.py"))
    cm.append(Turn(role="assistant", content="applied 4-space indent"))

    msgs = cm.context_for("indent style")
    roles = [m["role"] for m in msgs]
    assert roles[0] == "system"                              # facts block
    assert "Pinned facts" in msgs[0]["content"]
    assert "4-space" in msgs[0]["content"]
    # Recent turns are at the tail and preserve role.
    assert roles[-2:] == ["user", "assistant"]


def test_conv_memory_context_for_legacy_mode_raises(tmp_path: Path) -> None:
    cm = ConversationMemory(tmp_path / "conv.jsonl")
    with pytest.raises(RuntimeError, match="orchestrator mode"):
        cm.context_for("anything")


def test_conv_memory_summary_rolls_every_n(tmp_path: Path) -> None:
    cfg = MemoryConfig(db_path=str(tmp_path / "m.sqlite"),
                       short_window=10, summary_every=3)
    llm = _ScriptedLLM(["BULLETS"])
    cm = ConversationMemory(cfg=cfg, llm=llm)
    for i in range(3):
        cm.append(Turn(role="user", content=f"q{i}"))
    assert cm._summary_cache == "BULLETS"                    # type: ignore[attr-defined]
    msgs = cm.context_for("anything")
    # Summary block appears as a system message.
    assert any("Conversation summary" in m["content"] for m in msgs)


def test_conv_memory_episodic_only_persists_assistant_and_tool(tmp_path: Path) -> None:
    cfg = MemoryConfig(db_path=str(tmp_path / "m.sqlite"), summary_every=99)
    store = _StubStore()
    cm = ConversationMemory(cfg=cfg, store=store, embedder=_FakeEmbedder())
    cm.append(Turn(role="user",      content="hello"))      # not embedded
    cm.append(Turn(role="assistant", content="reply"))       # embedded
    cm.append(Turn(role="tool", tool="run_shell",
                    content="exit 0"))                       # embedded
    assert len(store) == 2


def test_conv_memory_orchestrator_facts_persist(tmp_path: Path) -> None:
    cfg = MemoryConfig(db_path=str(tmp_path / "m.sqlite"))
    cm1 = ConversationMemory(cfg=cfg)
    cm1.facts.set("project", "agent")
    cm2 = ConversationMemory(cfg=cfg)
    assert cm2.facts.get("project") == "agent"


def test_conv_memory_requires_path_or_cfg() -> None:
    with pytest.raises(TypeError, match="JSONL"):
        ConversationMemory()


def test_conv_memory_jsonl_rejects_turn_in_append(tmp_path: Path) -> None:
    cm = ConversationMemory(tmp_path / "c.jsonl")
    with pytest.raises(TypeError, match="Message"):
        cm.append(Turn(role="user", content="x"))


def test_conv_memory_positional_memory_config(tmp_path: Path) -> None:
    """`ConversationMemory(MemoryConfig(...))` (positional) also works."""
    cfg = MemoryConfig(db_path=str(tmp_path / "m.sqlite"), summary_every=99)
    cm = ConversationMemory(cfg)
    cm.append(Turn(role="user", content="hi"))
    assert len(cm.recent()) == 1
