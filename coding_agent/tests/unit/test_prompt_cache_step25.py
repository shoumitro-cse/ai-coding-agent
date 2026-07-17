"""Tests for plan section 25 — prompt caching."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agent.llm.base import LLMClient, LLMResponse, Message, ToolCall
from agent.llm.cache import (
    CacheConfig, CacheKeyBuilder, DiskCache, PromptCache,
)


# ----- helpers ------------------------------------------------------------
class FakeLLM(LLMClient):
    def __init__(self, content: str = "hello", tool_calls=None) -> None:
        self.content = content
        self.tool_calls = tool_calls or []
        self.calls = 0

    def chat(self, messages, *, tools=None, temperature=0.2, max_tokens=1024):
        self.calls += 1
        return LLMResponse(
            content=self.content,
            tool_calls=list(self.tool_calls),
            usage={"in": 5, "out": 5},
            model="fake",
        )


# ----- CacheConfig --------------------------------------------------------
def test_cache_config_defaults() -> None:
    c = CacheConfig()
    assert c.backend == "disk" and c.ttl_sec == 300


# ----- DiskCache ----------------------------------------------------------
def test_disk_cache_round_trip(tmp_path: Path) -> None:
    d = DiskCache(tmp_path)
    d.put("k", {"x": 1})
    assert d.get("k") == {"x": 1}


def test_disk_cache_miss_returns_none(tmp_path: Path) -> None:
    assert DiskCache(tmp_path).get("missing") is None


def test_disk_cache_ttl_expires(tmp_path: Path) -> None:
    fake_now = [1000.0]
    d = DiskCache(tmp_path, ttl_sec=10, clock=lambda: fake_now[0])
    d.put("k", {"x": 1})
    fake_now[0] += 5
    assert d.get("k") == {"x": 1}
    fake_now[0] += 10
    assert d.get("k") is None


def test_disk_cache_ttl_zero_never_expires(tmp_path: Path) -> None:
    fake_now = [1000.0]
    d = DiskCache(tmp_path, ttl_sec=0, clock=lambda: fake_now[0])
    d.put("k", {"x": 1})
    fake_now[0] += 1_000_000
    assert d.get("k") == {"x": 1}


def test_disk_cache_corrupt_file_returns_none(tmp_path: Path) -> None:
    d = DiskCache(tmp_path)
    (tmp_path / "k.json").write_text("not json")
    assert d.get("k") is None


# ----- CacheKeyBuilder ----------------------------------------------------
def test_key_builder_stable_for_same_input() -> None:
    kb = CacheKeyBuilder()
    msgs = [Message(role="user", content="hi")]
    assert kb.key(msgs) == kb.key(msgs)


def test_key_builder_changes_with_content() -> None:
    kb = CacheKeyBuilder()
    a = kb.key([Message(role="user", content="hi")])
    b = kb.key([Message(role="user", content="bye")])
    assert a != b


def test_key_builder_changes_with_temperature() -> None:
    kb = CacheKeyBuilder()
    msgs = [Message(role="user", content="x")]
    assert kb.key(msgs, temperature=0.0) != kb.key(msgs, temperature=0.7)


# ----- PromptCache decorator ---------------------------------------------
def test_prompt_cache_legacy_ctor(tmp_path: Path) -> None:
    inner = FakeLLM("first")
    pc = PromptCache(inner, tmp_path / "c")
    msgs = [Message(role="user", content="hi")]
    r1 = pc.chat(msgs)
    assert r1.content == "first"
    inner.content = "second"
    r2 = pc.chat(msgs)  # served from cache
    assert r2.content == "first"
    assert inner.calls == 1
    assert pc.hits == 1 and pc.misses == 1


def test_prompt_cache_cfg_ctor(tmp_path: Path) -> None:
    inner = FakeLLM("a")
    pc = PromptCache(inner, cfg=CacheConfig(cache_dir=str(tmp_path / "c")))
    pc.chat([Message(role="user", content="hi")])
    assert pc.misses == 1
    pc.chat([Message(role="user", content="hi")])
    assert pc.hits == 1


def test_prompt_cache_bypasses_tool_calls(tmp_path: Path) -> None:
    inner = FakeLLM("x")
    pc = PromptCache(inner, tmp_path)
    msgs = [
        Message(role="user", content="hi"),
        Message(role="assistant", content="", tool_calls=[ToolCall(id="1", name="t", arguments={})]),
    ]
    pc.chat(msgs)
    pc.chat(msgs)
    assert pc.bypassed == 2 and inner.calls == 2


def test_prompt_cache_bypasses_tool_role(tmp_path: Path) -> None:
    inner = FakeLLM("x")
    pc = PromptCache(inner, tmp_path)
    msgs = [
        Message(role="user", content="hi"),
        Message(role="tool", content="result"),
    ]
    pc.chat(msgs)
    assert pc.bypassed == 1 and pc.hits == 0 and pc.misses == 0


def test_prompt_cache_distinct_messages_distinct_entries(tmp_path: Path) -> None:
    inner = FakeLLM("x")
    pc = PromptCache(inner, tmp_path)
    pc.chat([Message(role="user", content="a")])
    pc.chat([Message(role="user", content="b")])
    assert inner.calls == 2 and pc.misses == 2 and pc.hits == 0


def test_prompt_cache_cache_dir_overrides_cfg(tmp_path: Path) -> None:
    """Passing cache_dir together with cfg uses cache_dir as the storage path."""
    target = tmp_path / "actual"
    pc = PromptCache(FakeLLM(), target, cfg=CacheConfig(cache_dir="/should/be/ignored"))
    pc.chat([Message(role="user", content="hi")])
    assert any(target.glob("*.json"))


def test_prompt_cache_inject_disk(tmp_path: Path) -> None:
    inner = FakeLLM("z")
    disk = DiskCache(tmp_path)
    pc = PromptCache(inner, disk=disk)
    msgs = [Message(role="user", content="hi")]
    pc.chat(msgs); pc.chat(msgs)
    assert pc.hits == 1


def test_prompt_cache_round_trips_tool_calls(tmp_path: Path) -> None:
    inner = FakeLLM(
        content="",
        tool_calls=[ToolCall(id="1", name="rg", arguments={"q": "hi"})],
    )
    pc = PromptCache(inner, tmp_path)
    msgs = [Message(role="user", content="hi")]
    r1 = pc.chat(msgs)
    r2 = pc.chat(msgs)
    assert r2.tool_calls[0].name == "rg"
    assert pc.hits == 1
