"""tests/fixtures/fake_mcp_server.py — minimal MCP stdio server for tests.

Implements just enough of the protocol that ``McpClient`` can:
* complete the ``initialize`` handshake
* list tools
* call ``echo`` (returns its arg) and ``boom`` (returns an error)
"""
from __future__ import annotations

import json
import sys


def _send(msg: dict) -> None:
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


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
            _send({"jsonrpc": "2.0", "id": rid, "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "fake", "version": "0"},
            }})
        elif method == "notifications/initialized":
            pass
        elif method == "tools/list":
            _send({"jsonrpc": "2.0", "id": rid, "result": {"tools": [
                {"name": "echo",
                 "description": "Echoes the input.",
                 "inputSchema": {"type": "object",
                                  "properties": {"msg": {"type": "string"}}}},
                {"name": "boom", "description": "Always errors.",
                 "inputSchema": {"type": "object"}},
            ]}})
        elif method == "tools/call":
            params = req.get("params") or {}
            name = params.get("name")
            args = params.get("arguments") or {}
            if name == "echo":
                _send({"jsonrpc": "2.0", "id": rid, "result": {
                    "content": [{"type": "text",
                                 "text": str(args.get("msg", ""))}]
                }})
            elif name == "boom":
                _send({"jsonrpc": "2.0", "id": rid,
                       "error": {"code": -32000, "message": "kaboom"}})
            else:
                _send({"jsonrpc": "2.0", "id": rid,
                       "error": {"code": -32601,
                                 "message": f"unknown tool {name!r}"}})
        else:
            _send({"jsonrpc": "2.0", "id": rid,
                   "error": {"code": -32601, "message": "method not found"}})


if __name__ == "__main__":
    main()
