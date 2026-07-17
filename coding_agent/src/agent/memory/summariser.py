"""memory/summariser.py — `Summariser` (plan §6.2).

LLM-driven rolling summary; called every N turns by
:class:`agent.memory.ConversationMemory`.

The summariser is intentionally tiny: feed it a list of :class:`Turn`,
get back a short paragraph that compresses the salient facts so the
short-term ring buffer can roll over without losing context.
"""
from __future__ import annotations

from agent.llm.base import LLMClient, Message
from agent.memory.types import Turn


_SYSTEM_PROMPT = (
    "You are a memory summariser for a coding agent. Compress the "
    "conversation below into ≤6 short bullets capturing: the user's goal, "
    "key decisions made, files/functions touched, and any open questions. "
    "Be terse — this replaces the raw turns. Output bullets only, no preamble."
)


class Summariser:
    def __init__(self, llm: LLMClient, *, max_tokens: int = 512,
                 temperature: float = 0.0) -> None:
        self._llm = llm
        self._max_tokens = int(max_tokens)
        self._temperature = float(temperature)

    def summarise(self, turns: list[Turn]) -> str:
        if not turns:
            return ""
        body = "\n".join(self._format(t) for t in turns)
        msgs = [
            Message(role="system", content=_SYSTEM_PROMPT),
            Message(role="user",   content=body),
        ]
        try:
            resp = self._llm.chat(
                msgs, temperature=self._temperature,
                max_tokens=self._max_tokens,
            )
        except Exception as e:                              # noqa: BLE001
            # Summarisation must never break the agent loop.
            return f"[summary failed: {type(e).__name__}: {e}]"
        return (resp.content or "").strip()

    # ---------- helpers ----------

    @staticmethod
    def _format(t: Turn) -> str:
        prefix = f"{t.role}" + (f"({t.tool})" if t.tool else "")
        # Truncate per-turn so a single mega-turn can't dominate.
        snippet = t.content if len(t.content) <= 800 else t.content[:800] + "…"
        return f"{prefix}: {snippet}"
