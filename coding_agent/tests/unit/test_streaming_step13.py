"""Tests for plan section 13 — streaming."""
from __future__ import annotations

import time
from typing import Iterator

import pytest

from agent.llm.base import LLMClient, LLMResponse, Message, ToolCall
from agent.llm.streaming import (
    AnthropicDecoder,
    EventDecoder,
    OllamaDecoder,
    OpenAiDecoder,
    SsePump,
    StreamConfig,
    StreamEvent,
    StreamingLLM,
    Throttler,
)


# ----- dataclasses --------------------------------------------------------
def test_stream_event_default_kind_only() -> None:
    ev = StreamEvent(kind="done")
    assert ev.text is None and ev.tool is None and ev.error is None


def test_stream_config_defaults() -> None:
    c = StreamConfig()
    assert c.flush_every_ms == 50 and c.abort_on_token is None


# ----- SsePump ------------------------------------------------------------
class _IterLinesResp:
    def __init__(self, lines):
        self._lines = lines

    def iter_lines(self):
        for ln in self._lines:
            yield ln


def test_sse_pump_iter_lines_response() -> None:
    out = list(SsePump(_IterLinesResp([b"a", b"", b"b", "c"])))
    assert out == [b"a", b"b", b"c"]


def test_sse_pump_plain_iterable() -> None:
    out = list(SsePump([b"x", "", "y"]))
    assert out == [b"x", b"y"]


# ----- EventDecoder ABC ---------------------------------------------------
def test_event_decoder_is_abstract() -> None:
    with pytest.raises(TypeError):
        EventDecoder()  # type: ignore[abstract]


# ----- OllamaDecoder ------------------------------------------------------
def test_ollama_decoder_token_then_done() -> None:
    d = OllamaDecoder()
    a = list(d.decode(b'{"message":{"content":"he"}}'))
    b = list(d.decode(b'{"message":{"content":"llo"},"done":true}'))
    assert [e.kind for e in a] == ["token"] and a[0].text == "he"
    kinds = [e.kind for e in b]
    assert "token" in kinds and "done" in kinds


def test_ollama_decoder_skips_garbage() -> None:
    assert list(OllamaDecoder().decode(b"not json")) == []


# ----- AnthropicDecoder ---------------------------------------------------
def test_anthropic_decoder_text_delta_and_done() -> None:
    d = AnthropicDecoder()
    payload = (b'data: {"type":"content_block_delta",'
               b'"delta":{"type":"text_delta","text":"hi"}}')
    out = list(d.decode(payload))
    assert out and out[0].kind == "token" and out[0].text == "hi"
    done = list(d.decode(b'data: [DONE]'))
    assert done and done[0].kind == "done"


def test_anthropic_decoder_ignores_non_data_lines() -> None:
    assert list(AnthropicDecoder().decode(b'event: ping')) == []


# ----- OpenAiDecoder ------------------------------------------------------
def test_openai_decoder_emits_tokens_and_finish() -> None:
    payload = (b'data: {"choices":[{"delta":{"content":"hi"},'
               b'"finish_reason":"stop"}]}')
    out = list(OpenAiDecoder().decode(payload))
    kinds = [e.kind for e in out]
    assert "token" in kinds and "done" in kinds


# ----- Throttler ----------------------------------------------------------
def test_throttler_zero_ms_passes_each_token() -> None:
    t = Throttler(every_ms=0)
    events = [StreamEvent(kind="token", text=c) for c in "abc"]
    out = list(t.coalesce(events))
    assert "".join(e.text or "" for e in out) == "abc"


def test_throttler_flushes_buffer_before_done() -> None:
    t = Throttler(every_ms=10_000)  # never trips on time
    events = [StreamEvent(kind="token", text="hi"),
              StreamEvent(kind="done")]
    out = list(t.coalesce(events))
    assert out[0].kind == "token" and out[0].text == "hi"
    assert out[-1].kind == "done"


def test_throttler_emits_tail_after_iteration() -> None:
    t = Throttler(every_ms=10_000)
    out = list(t.coalesce([StreamEvent(kind="token", text="x")]))
    assert out and out[-1].text == "x"


# ----- StreamingLLM -------------------------------------------------------
class _StubLLM(LLMClient):
    def __init__(self, content: str = "x", tcs: list[ToolCall] | None = None):
        self.content = content
        self.tcs = tcs or []

    def chat(self, messages, *, tools=None, temperature=0.2, max_tokens=1024):
        return LLMResponse(content=self.content, tool_calls=list(self.tcs))


class _StreamingInner(_StubLLM):
    def stream(self, messages, **kw) -> Iterator[str]:
        for ch in self.content:
            yield ch


def test_streaming_supports_stream_flag_inner_default_false() -> None:
    assert StreamingLLM(_StubLLM()).supports_stream is False


def test_streaming_supports_stream_flag_inner_overrides_true() -> None:
    assert StreamingLLM(_StreamingInner("hi")).supports_stream is True


def test_streaming_chat_passthrough() -> None:
    sl = StreamingLLM(_StubLLM("hello"))
    assert sl.chat([Message(role="user", content="hi")]).content == "hello"


def test_legacy_stream_yields_strings() -> None:
    sl = StreamingLLM(_StreamingInner("ab"))
    assert list(sl.stream([Message(role="user", content="x")])) == ["a", "b"]


def test_stream_events_synth_for_non_streaming_inner() -> None:
    sl = StreamingLLM(_StubLLM("hello"),
                      cfg=StreamConfig(flush_every_ms=0))
    out = list(sl.stream_events([Message(role="user", content="x")]))
    kinds = [e.kind for e in out]
    assert "token" in kinds and kinds[-1] == "done"
    assert "".join(e.text or "" for e in out if e.kind == "token") == "hello"


def test_stream_events_emits_tool_calls_for_non_streaming_inner() -> None:
    tc = ToolCall(id="t1", name="echo", arguments={})
    sl = StreamingLLM(_StubLLM("", tcs=[tc]),
                      cfg=StreamConfig(flush_every_ms=0))
    out = list(sl.stream_events([Message(role="user", content="x")]))
    tools = [e for e in out if e.kind == "tool_call"]
    assert tools and tools[0].tool is tc
    assert out[-1].kind == "done"


def test_stream_events_real_streaming_inner_appends_done() -> None:
    sl = StreamingLLM(_StreamingInner("ab"),
                      cfg=StreamConfig(flush_every_ms=0))
    out = list(sl.stream_events([Message(role="user", content="x")]))
    assert out[-1].kind == "done"
    assert "".join(e.text or "" for e in out if e.kind == "token") == "ab"


def test_cancel_short_circuits_legacy_stream() -> None:
    class _LongInner(_StubLLM):
        def stream(self, messages, **kw):
            for ch in "abcdefghij":
                yield ch
    sl = StreamingLLM(_LongInner())
    it = sl.stream([Message(role="user", content="x")])
    first = next(it)
    sl.cancel()
    rest = list(it)
    assert first == "a" and rest == []


def test_abort_on_token_stops_event_stream() -> None:
    class _MultiTokenInner(_StubLLM):
        def stream(self, messages, **kw):
            for piece in ["a", "stop", "b"]:
                yield piece
    sl = StreamingLLM(_MultiTokenInner(),
                      cfg=StreamConfig(flush_every_ms=0,
                                       abort_on_token="stop"))
    out = list(sl.stream_events([Message(role="user", content="x")]))
    text = "".join(e.text or "" for e in out if e.kind == "token")
    assert "stop" in text  # the trigger token is yielded
    # but nothing past it; "b" must not appear
    assert "b" not in text
