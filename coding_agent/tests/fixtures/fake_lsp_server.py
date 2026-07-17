"""tests/fixtures/fake_lsp_server.py — minimal LSP stdio server for tests.

Speaks just enough of the protocol that ``LspClient`` can:
* complete the ``initialize`` handshake
* accept ``textDocument/didOpen`` notifications
* answer ``textDocument/hover`` with a fixed MarkupContent payload
* answer ``textDocument/definition`` with a single Location
* respond to ``shutdown`` and exit on ``exit``
"""
from __future__ import annotations

import json
import sys


def _read_message():
    headers = {}
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            return None
        s = line.decode("ascii", errors="replace").strip()
        if not s:
            break
        if ":" in s:
            k, v = s.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    n = int(headers.get("content-length", "0") or 0)
    if n <= 0:
        return None
    body = sys.stdin.buffer.read(n)
    try:
        return json.loads(body.decode("utf-8"))
    except json.JSONDecodeError:
        return None


def _send(msg: dict) -> None:
    body = json.dumps(msg).encode("utf-8")
    sys.stdout.buffer.write(
        f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body
    )
    sys.stdout.buffer.flush()


def main() -> None:
    while True:
        msg = _read_message()
        if msg is None:
            return
        method = msg.get("method")
        rid = msg.get("id")
        if method == "initialize":
            _send({"jsonrpc": "2.0", "id": rid, "result": {
                "capabilities": {"hoverProvider": True,
                                  "definitionProvider": True},
                "serverInfo": {"name": "fake-lsp", "version": "0"},
            }})
        elif method == "initialized":
            pass
        elif method == "textDocument/didOpen":
            pass
        elif method == "textDocument/hover":
            _send({"jsonrpc": "2.0", "id": rid, "result": {
                "contents": {"kind": "markdown",
                              "value": "def add(a, b)\n\nReturns a+b."},
            }})
        elif method == "textDocument/definition":
            _send({"jsonrpc": "2.0", "id": rid, "result": [{
                "uri": "file:///tmp/x.py",
                "range": {"start": {"line": 4, "character": 2},
                            "end":   {"line": 4, "character": 8}},
            }]})
        elif method == "shutdown":
            _send({"jsonrpc": "2.0", "id": rid, "result": None})
        elif method == "exit":
            return
        else:
            if rid is not None:
                _send({"jsonrpc": "2.0", "id": rid,
                       "error": {"code": -32601, "message": "not found"}})


if __name__ == "__main__":
    main()
