"""llm/grok_client.py — `GrokClient` (xAI Grok, OpenAI-compatible API).

xAI exposes an OpenAI-compatible Chat Completions endpoint, so this
client is a thin subclass of :class:`OpenAIClient` that overrides the
base URL. Tool-use, streaming, and ``usage`` shape all match OpenAI.

Docs: https://docs.x.ai/api
"""
from __future__ import annotations

import httpx

from agent.llm.openai_client import OpenAIClient


class GrokClient(OpenAIClient):
    _URL = "https://api.x.ai/v1/chat/completions"

    def __init__(
        self,
        api_key: str,
        model:   str = "grok-4-fast",
        timeout: float = 120.0,
    ) -> None:
        if not api_key:
            raise ValueError("GrokClient: api_key is required")
        # Skip OpenAIClient.__init__ (which hardcodes the OpenAI base URL
        # in ``_http`` headers anyway aren't URL-bound, but we want a
        # different default model). Set everything explicitly.
        self._key   = api_key
        self._model = model
        self._http  = httpx.Client(timeout=timeout, headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type":  "application/json",
        })
