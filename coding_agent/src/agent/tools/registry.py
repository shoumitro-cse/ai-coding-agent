"""tools/registry.py — `ToolRegistry`.

Small in-memory router between LLM tool calls and concrete ``Tool``
instances. ``AgentLoop`` gives ``schemas()`` to the LLM, then calls
``dispatch(name, args)`` for every returned tool call.

Run-time state diagram (ASCII):

  Construction / registration:

      ToolRegistry(tools)
          |
          v
      _tools = {}
          |
          v
      for each tool:
       register(tool)
          |
          v
      +--------------------------+
      | tool.name exists?        |
      +------------+-------------+
       no       | yes
       |        v
       |   duplicate name?
       |        |
       |   +----+----+
       |   |         |
       v   yes       no
      ValueError     store _tools[tool.name] = tool
                |
                v
           for alias in tool.aliases:
            if alias is non-empty,
            alias != tool.name,
            and alias unused:
                _tools[alias] = same tool

  LLM schema path — `schemas()`:

      iterate _tools.values()
          |
          v
      skip duplicate object ids (aliases)
          |
          v
      return [{"name": tool.name, "schema": tool.schema}, ...]

  Prompt summary path — `summary()`:

      iterate name/tool pairs
          |
          v
      skip aliases by object id
          |
          v
      read schema.description, collapse whitespace, cap at 120 chars
          |
          v
      return one "- name: description" line per real tool

  Dispatch path — `dispatch(name, args)`:

      dispatch(name, args)
          |
          v
      get(name)
          |
      +------+-------------------+
      | found?                   |
      +------+-------------------+
     no   | yes
     |    v
     |  tool.run(**(args or {}))
     |        |
     |   +----+----------------+
     |   |                     |
     | success              exception
     |   |                     |
     v   v                     v
      raise KeyError         return ToolResult(
      "Unknown tool..."       ok=False,
                error="TypeError: ...")

Optional / default-constructed collaborators:

  Constructor args
    tools      list[Tool]       required; each tool must have `.name`,
                    `.schema`, and `.run(...)`

  Internal state
    _tools     dict[str, Tool]  maps canonical names and aliases to the
                    same Tool instance

  Optional Tool attributes
    aliases    iterable[str]    optional; aliases are registered only if
                    not empty, not equal to the canonical name,
                    and not already used

Public contract:
    register(tool)       add one tool plus aliases; raises on bad/duplicate name
    get(name)            return Tool or raise helpful KeyError
    names()              return all registered names, including aliases
    schemas()            return canonical tool schemas only (aliases skipped)
    summary()            human-readable canonical tool list
    dispatch(name,args)  return ToolResult; tool exceptions are captured
                instead of escaping into AgentLoop
"""
from __future__ import annotations

from typing import Any

from agent.tools.base import Tool, ToolResult


class ToolRegistry:
    def __init__(self, tools: list[Tool]) -> None:
        self._tools: dict[str, Tool] = {}
        for t in tools:
            self.register(t)

    def register(self, tool: Tool) -> None:
        if not tool.name:
            raise ValueError(f"Tool {type(tool).__name__} has no .name")
        if tool.name in self._tools:
            raise ValueError(f"Duplicate tool name: {tool.name}")
        self._tools[tool.name] = tool
        # Optional `aliases` tuple (plan §5 wants `run_command` next to `run_shell`).
        for alias in getattr(tool, "aliases", ()) or ():
            if alias and alias != tool.name and alias not in self._tools:
                self._tools[alias] = tool

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError as e:
            raise KeyError(f"Unknown tool: {name!r}. Have: {list(self._tools)}") from e

    def names(self) -> list[str]:
        return list(self._tools)

    def schemas(self) -> list[dict]:
        out: list[dict] = []
        seen: set[int] = set()
        for t in self._tools.values():
            if id(t) in seen:                          # skip alias entries
                continue
            seen.add(id(t))
            out.append({"name": t.name, "schema": t.schema})
        return out

    def summary(self) -> str:
        """One-line per tool, suitable for inlining in a SystemPrompt."""
        lines: list[str] = []
        seen: set[int] = set()
        for name, tool in self._tools.items():
            if id(tool) in seen:                       # skip alias entries
                continue
            seen.add(id(tool))
            desc = (tool.schema or {}).get("description") or ""
            desc = " ".join(desc.split())[:120]
            lines.append(f"- {name}: {desc}" if desc else f"- {name}")
        return "\n".join(lines)

    def dispatch(self, name: str, args: dict[str, Any] | None = None) -> ToolResult:
        tool = self.get(name)
        try:
            return tool.run(**(args or {}))
        except Exception as e:  # tool failures are surfaced, never raise to loop
            return ToolResult(ok=False, error=f"{type(e).__name__}: {e}")
