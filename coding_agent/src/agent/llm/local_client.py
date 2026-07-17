"""llm/local_client.py — `LocalLLMClient` (Ollama OpenAI-compatible chat API).

Free-default. Requires `ollama serve` running and a coder model pulled, e.g.:
    ollama pull qwen2.5-coder:7b
"""
from __future__ import annotations

import json

import httpx

from agent.llm.base import LLMClient, LLMResponse, Message, ToolCall


class LocalLLMClient(LLMClient):
    def __init__(
        self,
        model:    str  = "qwen2.5-coder:7b",
        base_url: str  = "http://127.0.0.1:11434",
        timeout:  float = 120.0,
    ) -> None:
        self._model = model
        self._url   = base_url.rstrip("/") + "/v1/chat/completions"
        self._http  = httpx.Client(timeout=timeout)

    def chat(self, messages, *, tools=None, temperature=0.2, max_tokens=1024) -> LLMResponse:
        payload = {
            "model": self._model,
            "messages": [self._enc(m) for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = [{"type": "function", "function": t} for t in tools]
        r = self._http.post(self._url, json=payload)
        r.raise_for_status()
        data = r.json()
        choice = data["choices"][0]["message"]
        calls: list[ToolCall] = []
        for tc in choice.get("tool_calls") or []:
            fn = tc.get("function", {})
            args = fn.get("arguments", "{}")
            try:
                args = json.loads(args) if isinstance(args, str) else args
            except json.JSONDecodeError:
                args = {"_raw": args}
            calls.append(ToolCall(id=tc.get("id", ""), name=fn.get("name", ""), arguments=args))
        return LLMResponse(
            content=choice.get("content") or "",
            tool_calls=calls,
            usage=data.get("usage", {}),
            model=data.get("model", self._model),
        )

    @staticmethod
    def _enc(m: Message) -> dict:
        d = {"role": m.role, "content": m.content}
        if m.name:           d["name"] = m.name
        if m.tool_call_id:   d["tool_call_id"] = m.tool_call_id
        return d
