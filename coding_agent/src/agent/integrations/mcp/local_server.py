"""integrations/mcp/local_server.py — built-in local MCP server.

This server is intentionally tiny and dependency-free so the CLI can
spawn it with ``python -m agent.integrations.mcp.local_server``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


_PROTOCOL_VERSION = "2024-11-05"
_SERVER_INFO = {"name": "agent.local_mcp", "version": "0.1"}
_TOOLS = [
    {
        "name": "workspace_info",
        "description": "Summarize the current workspace root and a target path.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "default": "."},
            },
        },
    },
    {
        "name": "list_dir",
        "description": "List directory entries under the current workspace root.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "default": "."},
            },
        },
    },
]


def _send(msg: dict) -> None:
    sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _json_error(rid: object, code: int, message: str) -> None:
    _send({"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": message}})


def _resolve_path(raw_path: str | None) -> Path:
    root = Path.cwd().resolve()
    target = (root / (raw_path or ".")).expanduser().resolve()
    if target == root or target.is_relative_to(root):
        return target
    raise PermissionError(f"path escapes workspace root: {raw_path!r}")


def _list_entries(path: Path) -> list[str]:
    if not path.is_dir():
        return []
    return [p.name for p in sorted(path.iterdir(), key=lambda p: p.name)[:50]]


def _workspace_info(args: dict) -> str:
    root = Path.cwd().resolve()
    target = _resolve_path(args.get("path"))
    payload = {
        "cwd": str(root),
        "path": "." if target == root else str(target.relative_to(root)),
        "is_dir": target.is_dir(),
        "entries": _list_entries(target),
    }
    return json.dumps(payload, indent=2)


def _list_dir(args: dict) -> str:
    target = _resolve_path(args.get("path"))
    entries = _list_entries(target)
    return "\n".join(entries)


def _call_tool(name: str, args: dict) -> str:
    if name == "workspace_info":
        return _workspace_info(args)
    if name == "list_dir":
        return _list_dir(args)
    raise KeyError(f"unknown tool: {name}")


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        method = req.get("method")
        rid = req.get("id")
        if method == "initialize":
            _send({
                "jsonrpc": "2.0",
                "id": rid,
                "result": {
                    "protocolVersion": _PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": _SERVER_INFO,
                },
            })
        elif method == "notifications/initialized":
            continue
        elif method == "tools/list":
            _send({"jsonrpc": "2.0", "id": rid, "result": {"tools": _TOOLS}})
        elif method == "tools/call":
            params = req.get("params") or {}
            tool_name = params.get("name")
            tool_args = params.get("arguments") or {}
            try:
                text = _call_tool(str(tool_name), dict(tool_args))
            except PermissionError as exc:
                _json_error(rid, -32001, str(exc))
            except KeyError as exc:
                _json_error(rid, -32601, str(exc))
            else:
                _send({"jsonrpc": "2.0", "id": rid, "result": {"content": [{"type": "text", "text": text}]}})
        else:
            _json_error(rid, -32601, "method not found")


if __name__ == "__main__":
    main()
