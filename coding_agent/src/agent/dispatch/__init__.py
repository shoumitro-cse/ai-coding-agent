"""dispatch/__init__.py — plan §9 tool-calling layer."""
from agent.dispatch.arg_validator import ArgValidator, ValidationError
from agent.dispatch.emulator import JsonToolEmulator
from agent.dispatch.tool_dispatcher import ToolDispatcher

__all__ = [
    "ArgValidator", "ValidationError",
    "ToolDispatcher", "JsonToolEmulator",
]
