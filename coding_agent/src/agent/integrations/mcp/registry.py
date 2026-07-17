"""integrations/mcp/registry.py — `McpRegistry` (plan §18).

Discovers MCP servers, instantiates one :class:`McpClient` per server,
and emits one :class:`McpToolAdapter` per remote tool into a local
``ToolRegistry`` (§9).

Two construction shapes:

* ``McpRegistry()`` — legacy; call ``add(name, client)`` then
  ``discover_tools()`` to materialise adapters.
* ``McpRegistry([McpServerConfig(...), ...])`` — §18 form; call
  ``register_into(tools)`` to spawn each server, list its tools, and
  register adapters into the supplied ``ToolRegistry``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from agent.integrations.mcp.adapter import McpToolAdapter
from agent.integrations.mcp.client import McpClient


# ---------------------------------------------------------------------------
# Wire format
# ---------------------------------------------------------------------------
@dataclass
class McpServerConfig:
    """One MCP server spec (stdio JSON-RPC)."""
    name:          str
    command:       str | list[str]              = ""
    args:          list[str]                    = field(default_factory=list)
    env:           dict[str, str]               = field(default_factory=dict)
    cwd:           str | None                   = None
    allowed_tools: set[str] | None              = None
    timeout:       float                        = 30.0

    @property
    def argv(self) -> list[str]:
        if isinstance(self.command, list):
            return list(self.command) + list(self.args)
        if not self.command:
            return list(self.args)
        return [self.command, *self.args]


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
class McpRegistry:
    def __init__(self, configs: Iterable[McpServerConfig] | None = None) -> None:
        self._clients: dict[str, McpClient] = {}
        self._configs: dict[str, McpServerConfig] = {}
        if configs:
            for cfg in configs:
                self._configs[cfg.name] = cfg

    # ----- legacy API ----------------------------------------------------
    def add(self, name: str, client: McpClient) -> None:
        self._clients[name] = client

    def discover_tools(self) -> list[McpToolAdapter]:
        out: list[McpToolAdapter] = []
        for name, client in list(self._clients.items()):
            cfg = self._configs.get(name)
            allow = cfg.allowed_tools if cfg else None
            try:
                for spec in client.list_tools():
                    tool_name = spec.get("name", "")
                    if allow is not None and tool_name not in allow:
                        continue
                    out.append(McpToolAdapter(
                        client, f"{name}.{tool_name}", spec.get("schema", {}), tool_name,
                    ))
            except (NotImplementedError, RuntimeError):
                continue
        return out

    # ----- §18 API -------------------------------------------------------
    def register_into(self, tools) -> list[McpToolAdapter]:
        """Spawn each configured server, list its tools, register adapters.

        Returns the list of adapters that were registered. Servers that
        fail to start are skipped; failure does not abort the others.
        """
        # Materialise clients for any configs not yet wired up.
        for name, cfg in self._configs.items():
            if name in self._clients:
                continue
            try:
                target = cfg.command
                if isinstance(target, str) and target.startswith(("http://", "https://")):
                    self._clients[name] = McpClient(target, env=cfg.env or None, cwd=cfg.cwd, timeout=cfg.timeout)
                    continue
                self._clients[name] = McpClient(
                    cfg.argv, env=cfg.env or None, cwd=cfg.cwd,
                    timeout=cfg.timeout,
                )
            except Exception:
                continue

        adapters = self.discover_tools()
        for ad in adapters:
            try:
                tools.register(ad)
            except Exception:
                continue
        return adapters

    def close(self) -> None:
        for c in list(self._clients.values()):
            try: c.close()
            except Exception: pass
        self._clients.clear()


__all__ = ["McpServerConfig", "McpRegistry"]

