"""dispatch/arg_validator.py — `ArgValidator` (plan §9 step 3).

Validates a tool's ``arguments`` dict against the tool's JSON Schema
**before** dispatch.  Uses the stdlib-friendly ``jsonschema`` package
when available; falls back to a tiny in-house validator otherwise so the
agent always boots.
"""
from __future__ import annotations

from typing import Any

from agent.tools.base import Tool

try:                                                # pragma: no cover - import guard
    import jsonschema as _js
    from jsonschema import ValidationError as _JSValidationError
    _HAS_JSONSCHEMA = True
except Exception:                                   # pragma: no cover
    _js = None
    _JSValidationError = None                       # type: ignore[assignment]
    _HAS_JSONSCHEMA = False


class ValidationError(ValueError):
    """Raised when LLM-supplied tool arguments don't fit the tool's schema."""

    def __init__(self, tool: str, message: str) -> None:
        super().__init__(f"{tool}: {message}")
        self.tool = tool
        self.message = message


_TYPE_MAP: dict[str, type | tuple[type, ...]] = {
    "string":  str,
    "integer": int,
    "number":  (int, float),
    "boolean": bool,
    "array":   list,
    "object":  dict,
    "null":    type(None),
}


class ArgValidator:
    """Validate tool args against the tool's JSON Schema."""

    def validate(self, tool: Tool, args: dict | None) -> dict:
        args = dict(args or {})
        schema = tool.schema or {}
        if _HAS_JSONSCHEMA:
            try:
                _js.validate(args, schema)          # type: ignore[union-attr]
            except _JSValidationError as e:         # type: ignore[misc]
                raise ValidationError(tool.name, e.message) from e
            return args
        # Fallback: minimal type + required check.
        return self._fallback(tool, args, schema)

    # -- internal ------------------------------------------------------

    def _fallback(self, tool: Tool, args: dict, schema: dict) -> dict:
        for key in schema.get("required", []):
            if key not in args:
                raise ValidationError(tool.name,
                                      f"missing required arg: {key}")
        for key, val in args.items():
            spec = (schema.get("properties") or {}).get(key)
            if not spec:
                continue
            t = spec.get("type")
            if t and t in _TYPE_MAP and not isinstance(val, _TYPE_MAP[t]):
                raise ValidationError(tool.name,
                                      f"{key!r} must be {t}")
        return args
