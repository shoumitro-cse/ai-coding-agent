"""llm/openai_client.py — `OpenAIClient` (Chat Completions API, native tool use).

Talks to OpenAI's REST API directly via httpx — no SDK required.
Docs: https://platform.openai.com/docs/api-reference/chat
"""
from __future__ import annotations

import json

import httpx

from agent.llm.base import LLMClient, LLMResponse, Message, ToolCall


class OpenAIClient(LLMClient):
    _URL = "https://api.openai.com/v1/chat/completions"

    def __init__(
        self,
        api_key: str,
        model:   str = "gpt-4o-mini",
        timeout: float = 120.0,
    ) -> None:
        if not api_key:
            raise ValueError("OpenAIClient: api_key is required")
        self._key   = api_key
        self._model = model
        self._http  = httpx.Client(timeout=timeout, headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type":  "application/json",
        })

    def chat(self, messages, *, tools=None, temperature=0.2, max_tokens=1024) -> LLMResponse:
        payload: dict = {
            "model":       self._model,
            "messages":    self._to_openai_messages(messages),
            "temperature": temperature,
            "max_tokens":  max_tokens,
        }
        if tools:
            payload["tools"] = [self._to_openai_tool(t) for t in tools]
            payload["tool_choice"] = "auto"

        r = self._http.post(self._URL, json=payload)
        if r.status_code >= 400:
            raise RuntimeError(f"OpenAI API {r.status_code}: {r.text[:500]}")
        data = r.json()

        choice = (data.get("choices") or [{}])[0]
        if choice.get("finish_reason") == "length":
            raise RuntimeError(
                f"OpenAI response truncated: hit max_tokens={max_tokens}. "
                f"Increase llm.max_tokens (config) or pass a larger value."
            )
        msg = choice.get("message", {}) or {}

        tool_calls: list[ToolCall] = []
        for tc in msg.get("tool_calls", []) or []:
            fn = tc.get("function", {}) or {}
            args_raw = fn.get("arguments", "") or "{}"
            try:
                args = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
            except json.JSONDecodeError:
                # Model emitted invalid JSON; keep the raw string so the
                # tool dispatcher can surface the parse error rather than
                # silently dropping the call.
                args = {"_raw": args_raw}
            tool_calls.append(ToolCall(
                id=tc.get("id", ""),
                name=fn.get("name", ""),
                arguments=args,
            ))

        return LLMResponse(
            content=msg.get("content") or "",
            tool_calls=tool_calls,
            usage=data.get("usage", {}) or {},
            model=data.get("model", self._model),
        )

    # ---------- helpers ----------

    @staticmethod
    def _to_openai_messages(messages: list[Message]) -> list[dict]:
        """Map ``Message`` to OpenAI Chat Completions message shape.

        - ``tool`` role → ``{"role": "tool", "tool_call_id", "content"}``
        - ``assistant`` with ``tool_calls`` → ``{"role": "assistant",
          "content", "tool_calls": [...]}``
        - everything else → ``{"role", "content"}``
        """
        out: list[dict] = []
        for m in messages:
            if m.role == "tool":
                out.append({
                    "role":         "tool",
                    "tool_call_id": m.tool_call_id or "",
                    "content":      m.content,
                })
            elif m.role == "assistant" and m.tool_calls:
                out.append({
                    "role":    "assistant",
                    "content": m.content or "",
                    "tool_calls": [{
                        "id":   tc.id,
                        "type": "function",
                        "function": {
                            "name":      tc.name,
                            "arguments": json.dumps(tc.arguments or {}),
                        },
                    } for tc in m.tool_calls],
                })
            else:
                out.append({"role": m.role, "content": m.content})
        return out

    @staticmethod
    def _to_openai_tool(t: dict) -> dict:
        """Registry exposes ``{'name', 'schema': <json-schema>}``; OpenAI
        wants ``{'type': 'function', 'function': {'name', 'description',
        'parameters'}}``. Schema is sanitised first \u2014 OpenAI's strict
        validator rejects JSON-Schema unions like ``type: ["string",
        "array"]``.
        """
        schema = t.get("schema") or {}
        params = OpenAIClient._sanitise_schema(schema) if schema.get("type") else {
            "type": "object", "properties": {},
        }
        return {
            "type": "function",
            "function": {
                "name":        t["name"],
                "description": schema.get("description", t["name"]),
                "parameters":  params,
            },
        }

    @classmethod
    def _sanitise_schema(cls, node):
        """Coerce JSON-Schema unions OpenAI rejects.

        OpenAI's function-calling validator accepts only a single string
        for ``type``. We collapse list-valued types: ``"null"`` members
        are dropped (and noted via ``nullable: true`` for documentation),
        the first remaining type wins. ``array`` types missing ``items``
        get a permissive ``items: {}`` fallback so the schema is valid.
        """
        if isinstance(node, dict):
            out: dict = {}
            for k, v in node.items():
                if k == "type" and isinstance(v, list):
                    non_null = [t for t in v if t != "null"]
                    if len(non_null) < len(v):
                        out["nullable"] = True
                    out["type"] = non_null[0] if non_null else "string"
                    continue
                out[k] = cls._sanitise_schema(v)
            if out.get("type") == "array" and "items" not in out:
                out["items"] = {}
            return out
        if isinstance(node, list):
            return [cls._sanitise_schema(v) for v in node]
        return node
