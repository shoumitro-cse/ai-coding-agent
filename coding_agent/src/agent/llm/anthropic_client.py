"""llm/anthropic_client.py — `AnthropicClient` (Messages API, native tool use).

Talks to Anthropic's REST API directly via httpx — no SDK required.
Docs: https://docs.anthropic.com/en/api/messages
"""
from __future__ import annotations

import httpx

from agent.llm.base import LLMClient, LLMResponse, Message, ToolCall


class AnthropicClient(LLMClient):
    _URL     = "https://api.anthropic.com/v1/messages"
    _VERSION = "2023-06-01"

    def __init__(
        self,
        api_key: str,
        model:   str = "claude-3-5-sonnet-latest",
        timeout: float = 120.0,
    ) -> None:
        if not api_key:
            raise ValueError("AnthropicClient: api_key is required")
        self._key   = api_key
        self._model = model
        self._http  = httpx.Client(timeout=timeout, headers={
            "x-api-key":         api_key,
            "anthropic-version": self._VERSION,
            "content-type":      "application/json",
        })

    def chat(self, messages, *, tools=None, temperature=0.2, max_tokens=1024) -> LLMResponse:
        system_text, msgs = self._split(messages)
        # Anthropic rejects empty `messages` and also rejects a list whose
        # first turn is a `tool_result` (orphan). After `_scrub_orphans`
        # both states are possible when memory replay drops a paired turn.
        # Recover the most-recent user/tool text from the original input so
        # the request stays valid instead of 400-ing.
        msgs = self._ensure_leading_user(msgs, messages)
        payload: dict = {
            "model":       self._model,
            "max_tokens":  max_tokens,
            "temperature": temperature,
            "messages":    msgs,
        }
        if system_text:
            payload["system"] = system_text
        if tools:
            payload["tools"] = [self._to_anthropic_tool(t) for t in tools]

        r = self._http.post(self._URL, json=payload)
        if r.status_code >= 400:
            raise RuntimeError(f"Anthropic API {r.status_code}: {r.text[:500]}")
        data = r.json()

        # Truncated responses corrupt tool_use blocks (missing required fields).
        # Surface a clear error rather than letting a half-formed call through.
        if data.get("stop_reason") == "max_tokens":
            raise RuntimeError(
                f"Anthropic response truncated: hit max_tokens={max_tokens}. "
                f"Increase llm.max_tokens (config) or pass a larger value."
            )

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in data.get("content", []):
            btype = block.get("type")
            if btype == "text":
                text_parts.append(block.get("text", ""))
            elif btype == "tool_use":
                tool_calls.append(ToolCall(
                    id=block.get("id", ""),
                    name=block.get("name", ""),
                    arguments=block.get("input", {}) or {},
                ))
        return LLMResponse(
            content="".join(text_parts),
            tool_calls=tool_calls,
            usage=self._normalise_usage(data.get("usage", {})),
            model=data.get("model", self._model),
        )

    @staticmethod
    def _normalise_usage(u: dict) -> dict:
        """Map Anthropic ``input_tokens`` / ``output_tokens`` onto the
        OpenAI-style ``prompt_tokens`` / ``completion_tokens`` keys that
        :class:`TracingLLM` and :class:`Router` read. Prompt-cache
        accounting (``cache_read_input_tokens`` and
        ``cache_creation_input_tokens``) is folded into ``prompt_tokens``
        so cost reporting reflects the *full* prompt that was billed,
        not just the uncached delta. Original keys are preserved for
        downstream consumers that want raw cache stats.
        """
        if not u:
            return {}
        out = dict(u)
        if "prompt_tokens" not in u:
            out["prompt_tokens"] = (
                int(u.get("input_tokens", 0))
                + int(u.get("cache_read_input_tokens", 0))
                + int(u.get("cache_creation_input_tokens", 0))
            )
        if "output_tokens" in u and "completion_tokens" not in u:
            out["completion_tokens"] = int(u["output_tokens"])
        return out

    @staticmethod
    def _split(messages: list[Message]) -> tuple[str, list[dict]]:
        """Anthropic takes `system` separately and only user/assistant in `messages`.
        Tool results become user turns containing `tool_result` blocks."""
        sys_parts: list[str] = []
        out: list[dict] = []
        for m in messages:
            if m.role == "system":
                sys_parts.append(m.content)
            elif m.role == "tool":
                out.append({
                    "role": "user",
                    "content": [{
                        "type":        "tool_result",
                        "tool_use_id": m.tool_call_id or "",
                        "content":     m.content,
                    }],
                })
            elif m.role == "assistant" and m.tool_calls:
                blocks: list[dict] = []
                if m.content:
                    blocks.append({"type": "text", "text": m.content})
                for tc in m.tool_calls:
                    blocks.append({
                        "type":  "tool_use",
                        "id":    tc.id,
                        "name":  tc.name,
                        "input": tc.arguments or {},
                    })
                out.append({"role": "assistant", "content": blocks})
            else:
                out.append({"role": m.role, "content": m.content})
        out = AnthropicClient._scrub_orphans(out)
        return "\n\n".join(sys_parts), out

    @staticmethod
    def _ensure_leading_user(msgs: list[dict], originals: list[Message]) -> list[dict]:
        """Guarantee the payload is non-empty and starts with a real user
        turn. Anthropic 400s on either an empty list or a leading
        ``tool_result`` (orphan after scrubbing).

        Recovery: walk the original messages newest-first, find the most
        recent user / tool message that still has text content, and prepend
        a fresh user turn carrying that text. If none can be found, fall
        back to a single ``"continue"`` ping so the API can respond.
        """
        def _is_orphan_tool_result(m: dict) -> bool:
            c = m.get("content")
            return (
                m.get("role") == "user"
                and isinstance(c, list)
                and bool(c)
                and all(isinstance(b, dict) and b.get("type") == "tool_result"
                        for b in c)
            )

        if msgs and not _is_orphan_tool_result(msgs[0]):
            return msgs

        recovered: str | None = None
        for m in reversed(originals or []):
            if m.role in ("user", "tool") and isinstance(m.content, str) and m.content.strip():
                recovered = m.content
                break
        if recovered is None:
            recovered = "continue"
        return [{"role": "user", "content": recovered}, *msgs]

    @staticmethod
    def _scrub_orphans(messages: list[dict]) -> list[dict]:
        """Remove unpaired tool_use / tool_result blocks.

        Anthropic requires every ``tool_result`` to follow an assistant
        message containing a matching ``tool_use``. Memory replay or budget
        truncation can leave orphans that the API rejects with a 400.
        We drop:
          - ``tool_result`` blocks whose ``tool_use_id`` was never declared
            by a prior assistant turn.
          - ``tool_use`` blocks that have no matching ``tool_result`` in the
            *immediately following* user turn (Anthropic requires that
            pairing). If an assistant message ends up with neither text nor
            any retained ``tool_use``, the message is dropped.
        """
        # Pass 1: collect known tool_use_ids per assistant message index.
        out: list[dict] = []
        for msg in messages:
            content = msg.get("content")
            if isinstance(content, list):
                # shallow copy so we can prune
                msg = {**msg, "content": list(content)}
            out.append(msg)

        # Pass 2: drop tool_result blocks whose id was never declared
        # by the *immediately previous* assistant message. Anthropic
        # requires strict adjacency: a tool_result must follow the
        # assistant turn that emitted the matching tool_use, with no
        # other turn in between.
        for i, msg in enumerate(out):
            if msg["role"] != "user" or not isinstance(msg["content"], list):
                continue
            prev = out[i - 1] if i > 0 else None
            declared: set[str] = set()
            if prev and prev["role"] == "assistant" and isinstance(prev["content"], list):
                for blk in prev["content"]:
                    if isinstance(blk, dict) and blk.get("type") == "tool_use":
                        declared.add(blk.get("id", ""))
            kept = [
                b for b in msg["content"]
                if not (isinstance(b, dict) and b.get("type") == "tool_result"
                        and b.get("tool_use_id") not in declared)
            ]
            msg["content"] = kept

        # Pass 3: for each assistant tool_use, check the immediately
        # following user message has a matching tool_result; if not, drop it.
        for i, msg in enumerate(out):
            if msg["role"] != "assistant" or not isinstance(msg["content"], list):
                continue
            nxt = out[i + 1] if i + 1 < len(out) else None
            results: set[str] = set()
            if nxt and nxt["role"] == "user" and isinstance(nxt["content"], list):
                for b in nxt["content"]:
                    if isinstance(b, dict) and b.get("type") == "tool_result":
                        results.add(b.get("tool_use_id", ""))
            kept = []
            for blk in msg["content"]:
                if isinstance(blk, dict) and blk.get("type") == "tool_use":
                    if blk.get("id") in results:
                        kept.append(blk)
                    # else drop the orphan tool_use
                else:
                    kept.append(blk)
            msg["content"] = kept

        # Pass 4: drop empty messages (no text, no blocks).
        cleaned: list[dict] = []
        for msg in out:
            c = msg["content"]
            if isinstance(c, list):
                if not c:
                    continue
            elif not c:
                continue
            cleaned.append(msg)
        return cleaned


    @staticmethod
    def _to_anthropic_tool(t: dict) -> dict:
        """Registry exposes {'name', 'schema': <json-schema>}; Anthropic wants
        {'name', 'description', 'input_schema'}."""
        schema = t.get("schema") or {}
        return {
            "name":         t["name"],
            "description":  schema.get("description", t["name"]),
            "input_schema": schema if schema.get("type") else {"type": "object", "properties": {}},
        }
