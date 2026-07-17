"""llm/streaming.py — `StreamingLLM` + helpers (plan section 13).

Four cooperating classes behind a single ``StreamingLLM(inner)`` decorator:

* :class:`StreamConfig`, :class:`StreamEvent` — dataclasses
* :class:`SsePump` — read raw chunks from any HTTP body iterator
* :class:`EventDecoder` (ABC) + :class:`OllamaDecoder`,
  :class:`AnthropicDecoder`, :class:`OpenAiDecoder` — backend bytes -> events
* :class:`Throttler` — coalesce token deltas to a flush interval
* :class:`StreamingLLM(LLMClient)` — adds :meth:`stream_events` and
  cooperative :meth:`cancel` on top of any inner ``LLMClient``.

The legacy ``stream(messages) -> Iterator[str]`` API is preserved verbatim
so existing callers and the CLI wiring keep working unchanged.
"""
from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator

from agent.llm.base import LLMClient, LLMResponse, Message, ToolCall


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class StreamEvent:
    """One token / tool-call delta / end-of-stream marker."""
    kind:  str            # "token" | "tool_call" | "tool_result" | "done" | "error"
    text:  str | None = None
    tool:  ToolCall | None = None
    error: str | None = None


@dataclass
class StreamConfig:
    flush_every_ms: int = 50
    abort_on_token: str | None = None  # e.g. user-typed "stop"


# ---------------------------------------------------------------------------
# SsePump — raw bytes iterator from any HTTP response-like
# ---------------------------------------------------------------------------
class SsePump:
    """Read SSE / JSON-line stream from any HTTP backend; yield ``bytes``.

    ``response`` may be:
    * a requests/urllib3 response with ``.iter_lines()``
    * any iterable of bytes/str
    """

    def __init__(self, response: Any) -> None:
        self._r = response

    def __iter__(self) -> Iterator[bytes]:
        r = self._r
        if hasattr(r, "iter_lines"):
            for line in r.iter_lines():
                if not line:
                    continue
                yield line if isinstance(line, bytes) else line.encode("utf-8")
            return
        for chunk in r:
            if not chunk:
                continue
            yield chunk if isinstance(chunk, bytes) else str(chunk).encode("utf-8")


# ---------------------------------------------------------------------------
# Event decoders — backend bytes -> StreamEvent
# ---------------------------------------------------------------------------
class EventDecoder(ABC):
    """Backend-specific bytes -> normalised :class:`StreamEvent` stream."""

    @abstractmethod
    def decode(self, chunk: bytes) -> Iterable[StreamEvent]: ...


class OllamaDecoder(EventDecoder):
    """Ollama ``/api/chat`` emits one JSON object per line."""

    def decode(self, chunk: bytes) -> Iterable[StreamEvent]:
        try:
            obj = json.loads(chunk.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return
        msg = obj.get("message") or {}
        text = msg.get("content")
        if text:
            yield StreamEvent(kind="token", text=text)
        if obj.get("done"):
            yield StreamEvent(kind="done")


class AnthropicDecoder(EventDecoder):
    """Anthropic SSE: ``data: {"type":"content_block_delta", ...}``."""

    def decode(self, chunk: bytes) -> Iterable[StreamEvent]:
        line = chunk.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            return
        body = line[5:].strip()
        if body == "[DONE]":
            yield StreamEvent(kind="done")
            return
        try:
            obj = json.loads(body)
        except ValueError:
            return
        kind = obj.get("type")
        if kind == "content_block_delta":
            delta = obj.get("delta") or {}
            if delta.get("type") == "text_delta" and delta.get("text"):
                yield StreamEvent(kind="token", text=delta["text"])
        elif kind == "message_stop":
            yield StreamEvent(kind="done")


class OpenAiDecoder(EventDecoder):
    """OpenAI SSE: ``data: {"choices":[{"delta":{"content":"..."}}]}``."""

    def decode(self, chunk: bytes) -> Iterable[StreamEvent]:
        line = chunk.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            return
        body = line[5:].strip()
        if body == "[DONE]":
            yield StreamEvent(kind="done")
            return
        try:
            obj = json.loads(body)
        except ValueError:
            return
        for ch in obj.get("choices", []):
            delta = ch.get("delta") or {}
            if delta.get("content"):
                yield StreamEvent(kind="token", text=delta["content"])
            if ch.get("finish_reason"):
                yield StreamEvent(kind="done")


# ---------------------------------------------------------------------------
# Throttler — coalesce token deltas to a flush interval
# ---------------------------------------------------------------------------
class Throttler:
    """Coalesce consecutive ``token`` events to a flush interval (ms).

    Non-token events (``tool_call``, ``done``, ``error``) flush immediately.
    """

    def __init__(self, every_ms: int) -> None:
        self.every = max(0.0, every_ms / 1000.0)

    def coalesce(self, events: Iterable[StreamEvent]) -> Iterator[StreamEvent]:
        buf: list[str] = []
        last_emit = time.monotonic()
        for ev in events:
            if ev.kind == "token" and ev.text is not None:
                buf.append(ev.text)
                if self.every <= 0 or (time.monotonic() - last_emit) >= self.every:
                    yield StreamEvent(kind="token", text="".join(buf))
                    buf.clear()
                    last_emit = time.monotonic()
                continue
            if buf:
                yield StreamEvent(kind="token", text="".join(buf))
                buf.clear()
                last_emit = time.monotonic()
            yield ev
        if buf:
            yield StreamEvent(kind="token", text="".join(buf))


# ---------------------------------------------------------------------------
# StreamingLLM decorator
# ---------------------------------------------------------------------------
class StreamingLLM(LLMClient):
    """Innermost decorator near the wire — exposes ``stream()`` for token-level UI.

    ``chat()`` always works. ``stream()`` falls back to a single-shot yield of
    the final ``content`` for backends that don't support server-sent events;
    callers that *require* true streaming should check ``self.supports_stream``.

    New in section 13: :meth:`stream_events` returns :class:`StreamEvent`
    objects (token / tool_call / done / error) coalesced through
    :class:`Throttler`. :meth:`cancel` requests cooperative abort of the
    in-flight stream.
    """

    def __init__(self, inner: LLMClient, cfg: StreamConfig | None = None) -> None:
        self._inner = inner
        self._cfg = cfg or StreamConfig()
        self._throttler = Throttler(self._cfg.flush_every_ms)
        self._cancelled = False
        # True only when the wrapped client overrides the ABC default stream().
        self.supports_stream = type(inner).stream is not LLMClient.stream

    # -- legacy / ABC -------------------------------------------------------
    def chat(self, messages, *, tools=None, temperature=0.2, max_tokens=1024) -> LLMResponse:
        return self._inner.chat(messages, tools=tools,
                                temperature=temperature, max_tokens=max_tokens)

    def stream(self, messages, **kwargs) -> Iterator[str]:
        # If inner overrode stream(), use the real token stream; otherwise the
        # ABC default (single-chunk yield from chat) takes effect.
        for piece in self._inner.stream(messages, **kwargs):
            if self._cancelled:
                break
            yield piece

    # -- new section 13 surface --------------------------------------------
    def stream_events(self, messages, **kwargs) -> Iterator[StreamEvent]:
        """Yield :class:`StreamEvent` instances coalesced through the throttler.

        Backends that don't override ``stream()`` synthesize a single ``token``
        event followed by ``done`` from the final ``content`` of ``chat()``.
        """
        self._cancelled = False
        try:
            raw = self._raw_events(messages, **kwargs)
            for ev in self._throttler.coalesce(self._abort_filter(raw)):
                yield ev
        except Exception as exc:  # pragma: no cover - defensive
            yield StreamEvent(kind="error", error=str(exc))

    def cancel(self) -> None:
        """Cooperative cancel: subsequent iteration of stream/stream_events stops."""
        self._cancelled = True

    # -- helpers ------------------------------------------------------------
    def _raw_events(self, messages, **kwargs) -> Iterator[StreamEvent]:
        if self.supports_stream:
            saw_any = False
            for piece in self._inner.stream(messages, **kwargs):
                if self._cancelled:
                    return
                saw_any = True
                if isinstance(piece, StreamEvent):
                    yield piece
                elif isinstance(piece, str):
                    yield StreamEvent(kind="token", text=piece)
                else:
                    yield StreamEvent(kind="token", text=str(piece))
            if saw_any:
                yield StreamEvent(kind="done")
            return
        resp = self._inner.chat(messages, **kwargs)
        if resp.content:
            yield StreamEvent(kind="token", text=resp.content)
        for tc in resp.tool_calls:
            yield StreamEvent(kind="tool_call", tool=tc)
        yield StreamEvent(kind="done")

    def _abort_filter(self, events: Iterable[StreamEvent]) -> Iterator[StreamEvent]:
        sentinel = self._cfg.abort_on_token
        for ev in events:
            if self._cancelled:
                return
            yield ev
            if sentinel and ev.kind == "token" and ev.text and sentinel in ev.text:
                self._cancelled = True
                return


__all__ = [
    "StreamConfig", "StreamEvent",
    "SsePump",
    "EventDecoder", "OllamaDecoder", "AnthropicDecoder", "OpenAiDecoder",
    "Throttler",
    "StreamingLLM",
]
