"""dispatch/tool_dispatcher.py — `ToolDispatcher` (plan §9 step 4).

Single dispatch path that every tool call must travel:

    validate args  →  SafetyGate.check_tool  →  Tool.run(**args)
                  →  truncate output       →  ToolResult

The class is deliberately stateless apart from injected collaborators.
The agent loop only ever calls :py:meth:`dispatch`.
"""
from __future__ import annotations

import json
from typing import Any

from agent.dispatch.arg_validator import ArgValidator, ValidationError
from agent.llm.base import ToolCall
from agent.safety.gate import SafetyGate
from agent.safety.types import PolicyDenied
from agent.tools.base import Tool, ToolResult
from agent.tools.registry import ToolRegistry
from agent.tools.run_shell import OutputTruncator


class ToolDispatcher:
    """Validate → SafetyGate → run → truncate → ToolResult."""

    def __init__(self, registry: ToolRegistry,
                 safety: SafetyGate | None = None,
                 truncator: OutputTruncator | None = None,
                 *, max_output_bytes: int = 8_000,
                 validator: ArgValidator | None = None) -> None:
        self._reg = registry
        self._safety = safety
        self._trunc = truncator or OutputTruncator(max_output_bytes)
        self._val = validator or ArgValidator()

    def dispatch(self, call: ToolCall) -> ToolResult:
        # 1. tool exists?
        try:
            tool: Tool = self._reg.get(call.name)
        except KeyError as e:
            return ToolResult(ok=False, error=str(e))

        # 2. validate args
        try:
            args = self._val.validate(tool, call.arguments or {})
        except ValidationError as e:
            return ToolResult(ok=False, error=f"invalid args: {e.message}")

        # 3. safety: record + cap
        if self._safety is not None:
            try:
                self._safety.check_tool(tool.name, args)
            except PolicyDenied as e:
                return ToolResult(ok=False, error=f"denied: {e.reason}")

        # 4. run — never let an exception escape the loop
        try:
            result = tool.run(**args)
        except Exception as e:
            return ToolResult(ok=False,
                              error=f"{type(e).__name__}: {e}")

        # Concrete tools may already return a ToolResult; otherwise wrap.
        if not isinstance(result, ToolResult):
            result = ToolResult(ok=True, data=result)

        # 5. truncate any oversized payload before it reaches the LLM.
        result.data = self._truncate(result.data)
        if result.error:
            result.error = self._trunc.truncate(result.error)
        return result

    # -- helpers -------------------------------------------------------

    def _truncate(self, data: Any) -> Any:
        if isinstance(data, str):
            return self._trunc.truncate(data)
        if isinstance(data, dict):
            return {k: self._truncate(v) for k, v in data.items()}
        if isinstance(data, list):
            return [self._truncate(v) for v in data]
        # For non-text payloads, serialise once and cap as JSON string only
        # if it's huge.  Leave compact dicts intact.
        try:
            blob = json.dumps(data, default=str)
        except Exception:
            return data
        if len(blob) <= self._trunc._max:           # type: ignore[attr-defined]
            return data
        return self._trunc.truncate(blob)
