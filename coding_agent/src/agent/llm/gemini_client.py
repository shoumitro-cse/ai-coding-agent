"""llm/gemini_client.py — `GeminiClient` (Google AI Studio REST, native tool use).

Talks to Google's Generative Language REST API directly via httpx — no SDK
required.  Docs: https://ai.google.dev/api/generate-content

Surface mirrors :class:`AnthropicClient`:
- Maps ``Message`` (system/user/assistant/tool) onto Gemini's ``contents``
  + ``systemInstruction`` shape.
- Translates ``Tool.schema`` (OpenAI-style JSON schema) into Gemini
  ``functionDeclarations``.
- Normalises ``usageMetadata`` onto the OpenAI-style
  ``prompt_tokens`` / ``completion_tokens`` keys :class:`TracingLLM`
  reads.
"""
from __future__ import annotations

import httpx

from agent.llm.base import LLMClient, LLMResponse, Message, ToolCall


class GeminiClient(LLMClient):
    _URL_TMPL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(
        self,
        api_key: str,
        model:   str = "gemini-2.0-flash",
        timeout: float = 120.0,
    ) -> None:
        if not api_key:
            raise ValueError("GeminiClient: api_key is required")
        self._key   = api_key
        self._model = model
        # Gemini takes the key as a query param; no auth header.
        self._http  = httpx.Client(timeout=timeout, headers={
            "content-type": "application/json",
        })

    def chat(self, messages, *, tools=None, temperature=0.2, max_tokens=1024) -> LLMResponse:
        system_text, contents = self._split(messages)
        contents = self._ensure_leading_user(contents, messages)

        payload: dict = {
            "contents": contents,
            "generationConfig": {
                "temperature":     temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        if system_text:
            payload["systemInstruction"] = {
                "role":  "user",
                "parts": [{"text": system_text}],
            }
        if tools:
            payload["tools"] = [{
                "functionDeclarations": [self._to_gemini_tool(t) for t in tools]
            }]

        url = self._URL_TMPL.format(model=self._model)
        r = self._http.post(url, params={"key": self._key}, json=payload)
        if r.status_code >= 400:
            raise RuntimeError(f"Gemini API {r.status_code}: {r.text[:500]}")
        data = r.json()

        cand = (data.get("candidates") or [{}])[0]
        finish = cand.get("finishReason") or ""
        if finish == "MAX_TOKENS":
            raise RuntimeError(
                f"Gemini response truncated: hit maxOutputTokens={max_tokens}. "
                f"Increase llm.max_tokens (config) or pass a larger value."
            )

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for i, part in enumerate(cand.get("content", {}).get("parts") or []):
            if "text" in part and part["text"]:
                text_parts.append(part["text"])
            elif "functionCall" in part:
                fc = part["functionCall"]
                tool_calls.append(ToolCall(
                    # Gemini doesn't return ids; synthesise stable ones so
                    # tool_result wiring downstream stays unambiguous.
                    id=f"call_{i}_{fc.get('name', 'fn')}",
                    name=fc.get("name", ""),
                    arguments=fc.get("args", {}) or {},
                ))

        return LLMResponse(
            content="".join(text_parts),
            tool_calls=tool_calls,
            usage=self._normalise_usage(data.get("usageMetadata", {})),
            model=data.get("modelVersion") or self._model,
        )

    # ---------- helpers ----------

    @staticmethod
    def _normalise_usage(u: dict) -> dict:
        """Map Gemini's ``promptTokenCount`` / ``candidatesTokenCount`` /
        ``cachedContentTokenCount`` onto the OpenAI-style
        ``prompt_tokens`` / ``completion_tokens`` keys :class:`TracingLLM`
        and :class:`Router` read. Cached prompt tokens are folded into
        ``prompt_tokens`` to match the way Anthropic accounting is
        reported, so cost figures are comparable across providers.
        """
        if not u:
            return {}
        out = dict(u)
        if "prompt_tokens" not in u:
            out["prompt_tokens"] = (
                int(u.get("promptTokenCount", 0))
                + int(u.get("cachedContentTokenCount", 0))
            )
        if "completion_tokens" not in u:
            out["completion_tokens"] = int(u.get("candidatesTokenCount", 0))
        return out

    @staticmethod
    def _split(messages: list[Message]) -> tuple[str, list[dict]]:
        """Gemini takes ``systemInstruction`` separately and only
        user/model in ``contents``. Tool results become user turns
        carrying ``functionResponse`` parts."""
        sys_parts: list[str] = []
        out: list[dict] = []
        for m in messages:
            if m.role == "system":
                sys_parts.append(m.content)
            elif m.role == "tool":
                # Gemini wants a structured response payload; wrap raw
                # string tool output under {"output": ...} so the model
                # can inspect it.
                out.append({
                    "role":  "user",
                    "parts": [{
                        "functionResponse": {
                            "name":     m.name or "",
                            "response": {"output": m.content},
                        }
                    }],
                })
            elif m.role == "assistant" and m.tool_calls:
                parts: list[dict] = []
                if m.content:
                    parts.append({"text": m.content})
                for tc in m.tool_calls:
                    parts.append({
                        "functionCall": {
                            "name": tc.name,
                            "args": tc.arguments or {},
                        }
                    })
                out.append({"role": "model", "parts": parts})
            else:
                role = "model" if m.role == "assistant" else "user"
                out.append({"role": role, "parts": [{"text": m.content}]})
        return "\n\n".join(sys_parts), out

    @staticmethod
    def _ensure_leading_user(contents: list[dict], originals: list[Message]) -> list[dict]:
        """Gemini 400s on an empty ``contents`` list and on a leading
        ``functionResponse`` (orphan after memory replay drops a paired
        turn). Recover the most-recent user/tool text and prepend a
        plain user turn so the request stays valid.
        """
        def _is_orphan_function_response(c: dict) -> bool:
            parts = c.get("parts") or []
            return (
                c.get("role") == "user"
                and bool(parts)
                and all("functionResponse" in p for p in parts)
            )

        if contents and not _is_orphan_function_response(contents[0]):
            return contents

        recovered: str | None = None
        for m in reversed(originals or []):
            if m.role in ("user", "tool") and isinstance(m.content, str) and m.content.strip():
                recovered = m.content
                break
        if recovered is None:
            recovered = "continue"
        return [
            {"role": "user", "parts": [{"text": recovered}]},
            *contents,
        ]

    @staticmethod
    def _to_gemini_tool(t: dict) -> dict:
        """Registry exposes ``{'name', 'schema': <json-schema>}``;
        Gemini wants ``{'name', 'description', 'parameters'}``. Strip
        JSON-schema keys Gemini rejects (``$schema``, ``additionalProperties``,
        ``default``).
        """
        schema = t.get("schema") or {}
        params = GeminiClient._sanitise_schema(schema) if schema.get("type") else {
            "type": "object", "properties": {}
        }
        return {
            "name":        t["name"],
            "description": schema.get("description", t["name"]),
            "parameters":  params,
        }

    _DROP_KEYS = frozenset({"$schema", "additionalProperties", "default", "examples"})

    @classmethod
    def _sanitise_schema(cls, node):
        """Recursively normalise a JSON schema for Gemini's strict
        validator. Handles two incompatibilities the SDK glosses over:

        * Drops keys Gemini rejects (``$schema``, ``additionalProperties``,
          ``default``, ``examples``).
        * Coerces list-valued ``type`` (JSON Schema union, e.g.
          ``["string", "null"]`` or ``["string", "array"]``) into a
          single string. ``"null"`` members are stripped and converted
          to ``nullable: true``; the first remaining type wins.
        """
        if isinstance(node, dict):
            out = {}
            for k, v in node.items():
                if k in cls._DROP_KEYS:
                    continue
                if k == "type" and isinstance(v, list):
                    non_null = [t for t in v if t != "null"]
                    if len(non_null) < len(v):
                        out["nullable"] = True
                    out["type"] = non_null[0] if non_null else "string"
                    continue
                out[k] = cls._sanitise_schema(v)
            return out
        if isinstance(node, list):
            return [cls._sanitise_schema(v) for v in node]
        return node
