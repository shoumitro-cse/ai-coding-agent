"""dispatch/emulator.py — `JsonToolEmulator` (plan §9 step 5).

Free local-model fallback for LLMs that can't natively emit tool-use
blocks.  Two responsibilities:

* :py:meth:`parse` — extract ``ToolCall`` objects from a model reply
  whose text contains JSON like ``{\"tool\": \"name\", \"arguments\": {...}}``.
* :py:meth:`render_results` — format a list of ``ToolResult`` objects as
  a single ``role=\"tool\"`` message body to send back to the model.

Recognised input shapes (most-permissive parser, in priority order):

1. A bare top-level JSON object (or array of them) the model emitted
   with no surrounding prose.
2. ```` ```json ... ``` ```` fenced blocks.
3. Loose ``{...}`` objects spliced into a sentence (best-effort regex).

Unknown tool names are dropped silently — emulation is a best-effort
shim, not a contract.
"""
from __future__ import annotations

import json
import re
import uuid
from typing import Any

from agent.llm.base import ToolCall
from agent.tools.base import ToolResult
from agent.tools.registry import ToolRegistry

_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", re.DOTALL)
# Python's ``re`` lacks recursion, so we use a non-nested {} matcher.
_OBJECT_SIMPLE = re.compile(r"\{[^{}]*\}", re.DOTALL)


class JsonToolEmulator:
    """Parse JSON-in-prompt tool calls; render results back as text."""

    def __init__(self, registry: ToolRegistry) -> None:
        self._reg = registry

    # -- parse ---------------------------------------------------------

    def parse(self, text: str) -> list[ToolCall]:
        if not text:
            return []
        candidates = self._candidates(text)
        out: list[ToolCall] = []
        seen: set[str] = set()
        for blob in candidates:
            try:
                obj = json.loads(blob)
            except Exception:
                continue
            for entry in self._iter(obj):
                call = self._to_call(entry)
                if call is None:
                    continue
                if call.name not in self._reg.names():
                    continue
                key = f"{call.name}:{json.dumps(call.arguments, sort_keys=True, default=str)}"
                if key in seen:
                    continue
                seen.add(key)
                out.append(call)
        return out

    # -- render --------------------------------------------------------

    def render_results(self, results: list[ToolResult]) -> str:
        rendered: list[dict[str, Any]] = []
        for r in results:
            entry: dict[str, Any] = {
                "ok":   r.ok,
                "data": r.data,
            }
            if r.error:
                entry["error"] = r.error
            rendered.append(entry)
        if len(rendered) == 1:
            return json.dumps(rendered[0], default=str, indent=2)
        return json.dumps(rendered, default=str, indent=2)

    # -- internal ------------------------------------------------------

    def _candidates(self, text: str) -> list[str]:
        text = text.strip()
        out: list[str] = []
        # 1. whole-message JSON.
        if text.startswith(("{", "[")):
            out.append(text)
        # 2. fenced ```json blocks.
        out.extend(_FENCE.findall(text))
        # 3. balanced {...} objects (handles nested braces).
        out.extend(self._balanced_objects(text))
        return out

    @staticmethod
    def _balanced_objects(text: str) -> list[str]:
        """Yield each top-level ``{...}`` substring with balanced braces."""
        out: list[str] = []
        depth = 0
        start = -1
        in_str = False
        esc = False
        for i, ch in enumerate(text):
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
                continue
            if ch == "{":
                if depth == 0:
                    start = i
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0 and start >= 0:
                    out.append(text[start : i + 1])
                    start = -1
        return out

    @staticmethod
    def _iter(obj: Any):
        if isinstance(obj, list):
            yield from obj
        elif isinstance(obj, dict):
            yield obj

    @staticmethod
    def _to_call(entry: Any) -> ToolCall | None:
        if not isinstance(entry, dict):
            return None
        name = entry.get("tool") or entry.get("name")
        if not isinstance(name, str):
            return None
        args = entry.get("arguments") or entry.get("args") or entry.get("input") or {}
        if not isinstance(args, dict):
            return None
        cid = str(entry.get("id") or f"emu-{uuid.uuid4().hex[:8]}")
        return ToolCall(id=cid, name=name, arguments=args)
