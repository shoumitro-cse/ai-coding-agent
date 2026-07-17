"""llm/cache.py — `PromptCache` (plan section 25).

Three cooperating classes behind a single ``PromptCache(inner).chat()``
decorator entry point:

* :class:`CacheConfig` — backend / dir / TTL knobs
* :class:`DiskCache` — sha256-keyed JSON file store (no daemon)
* :class:`CacheKeyBuilder` — extract the static prefix used as the key
* :class:`PromptCache` — :class:`LLMClient` decorator

Back-compat: legacy ``PromptCache(inner, cache_dir)`` ctor still works;
new form is ``PromptCache(inner, cfg=CacheConfig(cache_dir=...))``.
Mid-ReAct turns (messages containing ``tool`` role or ``tool_calls``)
bypass the cache automatically — replaying stale tool results is
unsafe.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent.llm.base import LLMClient, LLMResponse, ToolCall


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass
class CacheConfig:
    backend:   str  = "disk"
    cache_dir: str  = ".agent/cache"
    ttl_sec:   int  = 300


# ---------------------------------------------------------------------------
# DiskCache
# ---------------------------------------------------------------------------
class DiskCache:
    """sha256(prefix_bytes) → JSON file. No daemon, no eviction thread."""

    def __init__(
        self,
        cache_dir: str | Path,
        ttl_sec: int = 300,
        *,
        clock=time.time,
    ) -> None:
        self.dir = Path(cache_dir)
        self.ttl = int(ttl_sec)
        self._clock = clock
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass

    def _path(self, key: str) -> Path:
        return self.dir / f"{key}.json"

    def get(self, key: str) -> dict | None:
        p = self._path(key)
        if not p.is_file():
            return None
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
            inserted = payload.get("_inserted_at")
            if inserted is None:
                inserted = p.stat().st_mtime
            if self.ttl > 0 and (self._clock() - inserted) > self.ttl:
                return None
            data = payload.get("_data", payload)
            # When wrapped, return the inner data (without metadata).
            if "_data" in payload:
                return payload["_data"]
            return payload
        except (OSError, json.JSONDecodeError, TypeError):
            return None

    def put(self, key: str, response: dict) -> None:
        try:
            wrapped = {"_inserted_at": self._clock(), "_data": response}
            self._path(key).write_text(
                json.dumps(wrapped, default=str), encoding="utf-8",
            )
        except OSError:
            pass


# ---------------------------------------------------------------------------
# CacheKeyBuilder
# ---------------------------------------------------------------------------
class CacheKeyBuilder:
    """Hash the static-ish prefix of a chat request into a sha256 key.

    Includes: messages, tools schema, temperature, max_tokens. The history
    tail is part of the key (so different conversations don't collide), but
    we ensure deterministic JSON serialisation so the same prefix yields
    the same hash byte-for-byte across calls.
    """

    def key(
        self,
        messages: list[Any],
        tools: Any = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> str:
        blob = json.dumps(
            {
                "m": [self._msg(m) for m in messages],
                "t": tools,
                "T": temperature,
                "n": max_tokens,
            },
            sort_keys=True, default=self._fallback,
        ).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    @staticmethod
    def _msg(m: Any) -> dict:
        if isinstance(m, dict):
            return m
        return getattr(m, "__dict__", {"value": str(m)})

    @staticmethod
    def _fallback(x: Any) -> Any:
        if hasattr(x, "__dict__"):
            return x.__dict__
        return str(x)


# ---------------------------------------------------------------------------
# PromptCache decorator
# ---------------------------------------------------------------------------
class PromptCache(LLMClient):
    """Decorator wrapping any :class:`LLMClient` with a content-addressed disk cache.

    Folder layout::

        .agent/cache/
        ├── <sha256_a>.json   ← cached LLM response (first-turn, no tool traffic)
        ├── <sha256_b>.json
        └── ...

    Each JSON file::

        {
          "_inserted_at": 1778863963.42,       ← unix timestamp for TTL check
          "_data": {
            "content":    "...",               ← LLMResponse.content
            "tool_calls": [{id, name, args}],  ← LLMResponse.tool_calls
            "usage":      {prompt_tokens, ...}, ← token usage dict
            "model":      "gemini-2.5-pro"
          }
        }

    Key = ``sha256(messages + tool_schemas + temperature + max_tokens)``.
    Hits only when the full message array is byte-identical across calls.

    Mid-ReAct turns (messages with ``role="tool"`` or ``tool_calls``) bypass
    the cache entirely — replaying stale tool results is unsafe.  With
    ``--resume`` the prior conversation is prepended to messages, changing
    the key every run; cache hits require ``--no-resume`` or an identical
    cold start within the TTL window (default 300 s).
    """

    def __init__(
        self,
        inner: LLMClient,
        cache_dir: str | Path | None = None,
        *,
        cfg: CacheConfig | None = None,
        disk: DiskCache | None = None,
        key_builder: CacheKeyBuilder | None = None,
    ) -> None:
        self._inner = inner
        if cfg is None:
            cfg = CacheConfig(cache_dir=str(cache_dir) if cache_dir is not None else ".agent/cache")
        elif cache_dir is not None:
            cfg = CacheConfig(backend=cfg.backend, cache_dir=str(cache_dir), ttl_sec=cfg.ttl_sec)
        self._cfg = cfg
        self._disk = disk or DiskCache(cfg.cache_dir, cfg.ttl_sec)
        self._key = key_builder or CacheKeyBuilder()
        self.hits = 0
        self.misses = 0
        self.bypassed = 0

    # ---- helpers -------------------------------------------------------
    @staticmethod
    def _has_tool_traffic(messages) -> bool:
        for m in messages:
            role = m.get("role") if isinstance(m, dict) else getattr(m, "role", None)
            if role == "tool":
                return True
            tcs = m.get("tool_calls") if isinstance(m, dict) else getattr(m, "tool_calls", None)
            if tcs:
                return True
        return False

    @staticmethod
    def _to_response(d: dict) -> LLMResponse:
        return LLMResponse(
            content=d.get("content", ""),
            tool_calls=[ToolCall(**tc) for tc in d.get("tool_calls", [])],
            usage=d.get("usage", {}),
            model=d.get("model", ""),
        )

    @staticmethod
    def _to_dict(resp: LLMResponse) -> dict:
        return {
            "content":    resp.content,
            "tool_calls": [tc.__dict__ for tc in resp.tool_calls],
            "usage":      resp.usage,
            "model":      resp.model,
        }

    # ---- LLMClient interface ------------------------------------------
    def chat(self, messages, *, tools=None, temperature=0.2, max_tokens=1024) -> LLMResponse:
        # Step 1: bypass — if messages contain role="tool" or tool_calls,
        #         skip the cache (replaying stale tool results is unsafe).
        if self._has_tool_traffic(messages):
            self.bypassed += 1
            return self._inner.chat(
                messages, tools=tools, temperature=temperature, max_tokens=max_tokens,
            )

        # Step 2: build cache key — sha256(messages + tools + temp + max_tokens).
        #         Same prompt byte-for-byte → same key → potential hit.
        key = self._key.key(messages, tools, temperature, max_tokens)

        # Step 3: disk lookup — check .agent/cache/<key>.json exists and TTL valid.
        #         Returns parsed _data dict on hit, None on miss or expiry.
        cached = self._disk.get(key)

        print(f"PromptCache: cache key {key}, hit: {cached is not None}")
        print(f"PromptCache: cached response: {cached}")
        
        # Step 4: cache hit — deserialise the stored dict back into an LLMResponse
        #         and return immediately (no LLM call, no cost, no latency).
        if cached is not None:
            self.hits += 1
            return self._to_response(cached)

        # Step 5: cache miss — call the real LLM provider (Gemini / OpenAI / etc).
        self.misses += 1
        resp = self._inner.chat(
            messages, tools=tools, temperature=temperature, max_tokens=max_tokens,
        )

        # Step 6: store — write .agent/cache/<key>.json with _inserted_at timestamp
        #         so future identical calls within TTL (300s) return instantly.
        self._disk.put(key, self._to_dict(resp))
        return resp


__all__ = ["CacheConfig", "DiskCache", "CacheKeyBuilder", "PromptCache"]
