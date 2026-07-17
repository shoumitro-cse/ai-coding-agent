"""llm/redacting_llm.py — `RedactingLLM` decorator."""
from __future__ import annotations

from agent.llm.base import LLMClient, LLMResponse, Message
from agent.llm.redact import Redactor


class RedactingLLM(LLMClient):
    def __init__(self, inner: LLMClient, redactor: Redactor) -> None:
        self._inner = inner
        self._r = redactor

    def chat(self, messages, *, tools=None, temperature=0.2, max_tokens=1024) -> LLMResponse:
        # Preserve tool_calls — dropping them breaks the Anthropic tool_use/tool_result pairing.
        clean = [
            Message(
                role=m.role,
                content=self._r.redact(m.content),
                name=m.name,
                tool_call_id=m.tool_call_id,
                tool_calls=list(m.tool_calls),
            )
            for m in messages
        ]
        resp = self._inner.chat(clean, tools=tools, temperature=temperature, max_tokens=max_tokens)
        resp.content = self._r.redact(resp.content)
        return resp
