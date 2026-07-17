"""tests/unit/test_dispatch_step9.py — plan §9 unit tests.

Covers `ArgValidator`, `ToolDispatcher` (validate→safety→run→truncate),
`JsonToolEmulator` (parse + render), and `ToolRegistry.summary()`.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from agent.dispatch import (
    ArgValidator, JsonToolEmulator, ToolDispatcher, ValidationError,
)
from agent.llm.base import ToolCall
from agent.safety import (
    AuditLog, IgnoreMatcher, Mode, PermissionPolicy, SafetyConfig, SafetyGate,
)
from agent.tools.base import Tool, ToolResult
from agent.tools.registry import ToolRegistry
from agent.tools.run_shell import OutputTruncator


# ============================================================================
# fixtures
# ============================================================================

class _EchoTool(Tool):
    name = "echo"
    schema = {
        "type": "object",
        "description": "Echo a string back.",
        "properties": {
            "text":  {"type": "string"},
            "times": {"type": "integer", "minimum": 1},
        },
        "required": ["text"],
    }
    def __init__(self) -> None:
        self.calls: list[dict] = []
    def run(self, text: str, times: int = 1) -> ToolResult:
        self.calls.append({"text": text, "times": times})
        return ToolResult(ok=True, data={"output": text * times})


class _RaisingTool(Tool):
    name = "boom"
    schema = {"type": "object", "properties": {}}
    def run(self) -> ToolResult:
        raise RuntimeError("kaboom")


class _BareTool(Tool):
    """Returns a non-ToolResult so dispatcher must wrap it."""
    name = "bare"
    schema = {"type": "object", "properties": {"n": {"type": "integer"}},
              "required": ["n"]}
    def run(self, n: int) -> dict:
        return {"value": "x" * n}


def _registry(*tools: Tool) -> ToolRegistry:
    return ToolRegistry(list(tools))


# ============================================================================
# ArgValidator
# ============================================================================

def test_validator_accepts_valid_args() -> None:
    out = ArgValidator().validate(_EchoTool(), {"text": "hi", "times": 3})
    assert out == {"text": "hi", "times": 3}


def test_validator_missing_required() -> None:
    with pytest.raises(ValidationError, match="text"):
        ArgValidator().validate(_EchoTool(), {})


def test_validator_wrong_type() -> None:
    with pytest.raises(ValidationError):
        ArgValidator().validate(_EchoTool(), {"text": 123})


def test_validator_extra_keys_ok() -> None:
    """Schemas without ``additionalProperties: false`` accept extras."""
    out = ArgValidator().validate(_EchoTool(), {"text": "x", "junk": 1})
    assert out["text"] == "x"


def test_validator_handles_none_args() -> None:
    """Some tools have no args; validator must accept ``None``."""
    out = ArgValidator().validate(_RaisingTool(), None)
    assert out == {}


# ============================================================================
# ToolDispatcher
# ============================================================================

def _disp(reg: ToolRegistry, *, safety: SafetyGate | None = None,
          max_bytes: int = 8000) -> ToolDispatcher:
    return ToolDispatcher(reg, safety=safety,
                          truncator=OutputTruncator(max_bytes))


def test_dispatcher_happy_path() -> None:
    echo = _EchoTool()
    d = _disp(_registry(echo))
    res = d.dispatch(ToolCall(id="1", name="echo",
                              arguments={"text": "hi", "times": 2}))
    assert res.ok and res.data == {"output": "hihi"}
    assert echo.calls == [{"text": "hi", "times": 2}]


def test_dispatcher_unknown_tool() -> None:
    res = _disp(_registry(_EchoTool())).dispatch(
        ToolCall(id="x", name="ghost", arguments={}))
    assert not res.ok and "Unknown tool" in (res.error or "")


def test_dispatcher_invalid_args_returns_error() -> None:
    res = _disp(_registry(_EchoTool())).dispatch(
        ToolCall(id="1", name="echo", arguments={}))
    assert not res.ok and "invalid args" in (res.error or "")


def test_dispatcher_swallows_tool_exception() -> None:
    res = _disp(_registry(_RaisingTool())).dispatch(
        ToolCall(id="1", name="boom", arguments={}))
    assert not res.ok and "kaboom" in (res.error or "")


def test_dispatcher_wraps_bare_return() -> None:
    res = _disp(_registry(_BareTool())).dispatch(
        ToolCall(id="1", name="bare", arguments={"n": 3}))
    assert res.ok and res.data == {"value": "xxx"}


def test_dispatcher_truncates_large_string_payload() -> None:
    big = "z" * 5000
    class _BigTool(Tool):
        name = "big"; schema = {"type": "object", "properties": {}}
        def run(self) -> ToolResult:
            return ToolResult(ok=True, data=big)
    d = _disp(_registry(_BigTool()), max_bytes=500)
    res = d.dispatch(ToolCall(id="1", name="big", arguments={}))
    assert res.ok and len(res.data.encode("utf-8")) <= 500
    assert "truncated" in res.data


def test_dispatcher_truncates_inside_dict_values() -> None:
    big = "y" * 4000
    class _T(Tool):
        name = "t"; schema = {"type": "object", "properties": {}}
        def run(self) -> ToolResult:
            return ToolResult(ok=True, data={"log": big, "n": 5})
    d = _disp(_registry(_T()), max_bytes=400)
    res = d.dispatch(ToolCall(id="1", name="t", arguments={}))
    assert res.ok and res.data["n"] == 5
    assert "truncated" in res.data["log"]


def test_dispatcher_routes_through_safety_gate(tmp_path: Path) -> None:
    audit = AuditLog(tmp_path / "audit.jsonl")
    gate = SafetyGate(
        PermissionPolicy(mode=Mode.EDIT_AND_RUN), IgnoreMatcher([]),
        tmp_path,
        cfg=SafetyConfig(repo_root=str(tmp_path), max_calls=1),
        audit=audit,
    )
    d = _disp(_registry(_EchoTool()), safety=gate)
    r1 = d.dispatch(ToolCall(id="1", name="echo",
                              arguments={"text": "ok"}))
    assert r1.ok
    # Second call exceeds the rate limit → denied.
    r2 = d.dispatch(ToolCall(id="2", name="echo",
                              arguments={"text": "ok"}))
    assert not r2.ok and "denied" in (r2.error or "")


# ============================================================================
# JsonToolEmulator
# ============================================================================

def test_emulator_parses_bare_object() -> None:
    em = JsonToolEmulator(_registry(_EchoTool()))
    calls = em.parse('{"tool": "echo", "arguments": {"text": "hi"}}')
    assert len(calls) == 1
    assert calls[0].name == "echo" and calls[0].arguments == {"text": "hi"}
    assert calls[0].id


def test_emulator_parses_fenced_block() -> None:
    em = JsonToolEmulator(_registry(_EchoTool()))
    text = 'Sure, I will run:\n```json\n{"name": "echo", "args": {"text": "yo"}}\n```\nthen wait.'
    calls = em.parse(text)
    assert len(calls) == 1 and calls[0].arguments == {"text": "yo"}


def test_emulator_parses_array() -> None:
    em = JsonToolEmulator(_registry(_EchoTool()))
    calls = em.parse('[{"tool":"echo","arguments":{"text":"a"}},'
                      ' {"tool":"echo","arguments":{"text":"b"}}]')
    assert [c.arguments["text"] for c in calls] == ["a", "b"]


def test_emulator_drops_unknown_tools() -> None:
    em = JsonToolEmulator(_registry(_EchoTool()))
    calls = em.parse('{"tool": "no_such", "arguments": {}}')
    assert calls == []


def test_emulator_drops_malformed_json() -> None:
    em = JsonToolEmulator(_registry(_EchoTool()))
    assert em.parse("not json at all") == []
    assert em.parse("") == []


def test_emulator_dedupes_repeated_calls() -> None:
    em = JsonToolEmulator(_registry(_EchoTool()))
    text = ('{"tool":"echo","arguments":{"text":"x"}} ' * 2)
    calls = em.parse(text)
    assert len(calls) == 1


def test_emulator_render_results_single() -> None:
    em = JsonToolEmulator(_registry(_EchoTool()))
    out = em.render_results([ToolResult(ok=True, data={"x": 1})])
    assert '"ok": true' in out and '"x": 1' in out


def test_emulator_render_results_multi_includes_error() -> None:
    em = JsonToolEmulator(_registry(_EchoTool()))
    out = em.render_results([
        ToolResult(ok=True, data="fine"),
        ToolResult(ok=False, error="nope"),
    ])
    assert '"error": "nope"' in out and '"ok": false' in out


# ============================================================================
# ToolRegistry.summary()  (added in §9)
# ============================================================================

def test_registry_summary_one_line_per_tool() -> None:
    reg = _registry(_EchoTool(), _RaisingTool())
    out = reg.summary()
    assert "echo: Echo a string back." in out
    assert "boom" in out
    assert out.count("\n") == 1                             # exactly 2 lines


def test_registry_summary_skips_alias_entries() -> None:
    class _Aliased(Tool):
        name = "primary"
        aliases = ("alias_a",)
        schema = {"type": "object", "description": "P"}
        def run(self) -> ToolResult:                        # pragma: no cover
            return ToolResult(ok=True)
    reg = _registry(_Aliased())
    assert reg.summary().count("primary") == 1
    assert "alias_a" not in reg.summary()
