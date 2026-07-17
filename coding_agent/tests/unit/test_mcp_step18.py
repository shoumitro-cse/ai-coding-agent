"""Tests for plan section 18 — MCP integration."""
from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from agent.integrations.mcp import (
    McpClient, McpRegistry, McpServerConfig, McpToolAdapter,
)


# ----- helpers ------------------------------------------------------------
class _StubClient:
    """Stands in for McpClient without spawning a subprocess."""
    def __init__(self, tools: list[dict] | None = None,
                 fail_call: bool = False) -> None:
        self._tools = tools or []
        self._fail_call = fail_call
        self.calls: list[tuple[str, dict]] = []
        self.closed = False

    def list_tools(self) -> list[dict]:
        return self._tools

    def call_tool(self, name: str, args: dict) -> dict:
        self.calls.append((name, args))
        if self._fail_call:
            raise RuntimeError("boom")
        return {"content": [{"type": "text", "text": "ok"}],
                "text": "ok", "isError": False}

    def close(self) -> None:
        self.closed = True


class _StubToolRegistry:
    def __init__(self) -> None:
        self.registered: list = []
    def register(self, tool) -> None:
        self.registered.append(tool)


class _HttpMcpHandler(BaseHTTPRequestHandler):
    seen: list[dict] = []

    def log_message(self, format, *args):
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length) or b"{}")
        method = payload.get("method")
        rid = payload.get("id")
        _HttpMcpHandler.seen.append({
            "method": method,
            "accept": self.headers.get("Accept", ""),
            "session": self.headers.get("MCP-Session-Id", ""),
            "proto": self.headers.get("MCP-Protocol-Version", ""),
        })

        if method == "initialize":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("MCP-Session-Id", "sess-1")
            self.end_headers()
            msg = {
                "jsonrpc": "2.0",
                "id": rid,
                "result": {
                    "protocolVersion": "2025-11-25",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "http-fake", "version": "0"},
                },
            }
            self.wfile.write(f"data: {json.dumps(msg)}\n\n".encode("utf-8"))
            self.wfile.flush()
            return

        if method == "notifications/initialized":
            self.send_response(202)
            self.end_headers()
            return

        if method == "tools/list":
            assert self.headers.get("MCP-Session-Id") == "sess-1"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            body = {
                "jsonrpc": "2.0",
                "id": rid,
                "result": {"tools": [
                    {
                        "name": "echo",
                        "description": "Echo tool",
                        "inputSchema": {"type": "object"},
                    },
                ]},
            }
            self.wfile.write(json.dumps(body).encode("utf-8"))
            return

        if method == "tools/call":
            assert self.headers.get("MCP-Session-Id") == "sess-1"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            args = payload.get("params", {}).get("arguments", {})
            body = {
                "jsonrpc": "2.0",
                "id": rid,
                "result": {
                    "content": [{"type": "text", "text": args.get("msg", "")}],
                    "structuredContent": {"echo": args.get("msg", "")},
                },
            }
            self.wfile.write(json.dumps(body).encode("utf-8"))
            return

        self.send_response(404)
        self.end_headers()


def _serve_http_mcp() -> tuple[ThreadingHTTPServer, threading.Thread, str]:
    _HttpMcpHandler.seen = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _HttpMcpHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    return server, thread, f"http://{host}:{port}/mcp"


# ----- McpServerConfig ---------------------------------------------------
def test_server_config_defaults() -> None:
    c = McpServerConfig(name="srv", command="mcp-fs")
    assert c.argv == ["mcp-fs"]
    assert c.allowed_tools is None
    assert c.timeout == 30.0


def test_server_config_argv_with_args() -> None:
    c = McpServerConfig(name="srv", command="mcp-fs", args=["--root", "/tmp"])
    assert c.argv == ["mcp-fs", "--root", "/tmp"]


def test_server_config_argv_command_list() -> None:
    c = McpServerConfig(name="srv", command=["python", "-m", "fs"], args=["--x"])
    assert c.argv == ["python", "-m", "fs", "--x"]


def test_server_config_argv_command_empty_uses_args_only() -> None:
    c = McpServerConfig(name="srv", args=["./mcp-bin"])
    assert c.argv == ["./mcp-bin"]


# ----- McpRegistry -------------------------------------------------------
def test_registry_legacy_add_and_discover() -> None:
    r = McpRegistry()
    stub = _StubClient(tools=[
        {"name": "ping", "description": "p", "schema": {"type": "object"}},
    ])
    r.add("srv", stub)
    adapters = r.discover_tools()
    assert len(adapters) == 1
    assert adapters[0].name == "srv.ping"
    assert isinstance(adapters[0], McpToolAdapter)


def test_registry_filters_by_allowed_tools() -> None:
    cfg = McpServerConfig(name="srv", command="x", allowed_tools={"ok"})
    r = McpRegistry([cfg])
    r.add("srv", _StubClient(tools=[
        {"name": "ok",   "schema": {}},
        {"name": "deny", "schema": {}},
    ]))
    adapters = r.discover_tools()
    assert [a.name for a in adapters] == ["srv.ok"]


def test_registry_skips_failing_servers() -> None:
    class _BoomClient:
        def list_tools(self): raise RuntimeError("nope")
        def call_tool(self, *a, **k): raise NotImplementedError
    r = McpRegistry()
    r.add("bad", _BoomClient())
    r.add("good", _StubClient(tools=[{"name": "ping", "schema": {}}]))
    adapters = r.discover_tools()
    assert [a.name for a in adapters] == ["good.ping"]


def test_registry_register_into_uses_existing_clients() -> None:
    r = McpRegistry([McpServerConfig(name="srv", command="x")])
    r.add("srv", _StubClient(tools=[{"name": "a", "schema": {}}]))
    tools = _StubToolRegistry()
    adapters = r.register_into(tools)
    assert [t.name for t in tools.registered] == ["srv.a"]
    assert len(adapters) == 1


def test_registry_register_into_spawns_configured_local_server(tmp_path) -> None:
    cfg = McpServerConfig(
        name="local",
        command=[sys.executable, "-m", "agent.integrations.mcp.local_server"],
        cwd=str(tmp_path),
    )
    r = McpRegistry([cfg])
    tools = _StubToolRegistry()
    try:
        adapters = r.register_into(tools)
        assert [a.name for a in adapters] == ["local.workspace_info", "local.list_dir"]
        assert [t.name for t in tools.registered] == ["local.workspace_info", "local.list_dir"]
    finally:
        r.close()


def test_registry_register_into_supports_http_url_server() -> None:
    server, thread, url = _serve_http_mcp()
    try:
        r = McpRegistry([McpServerConfig(name="remote", command=url)])
        tools = _StubToolRegistry()
        adapters = r.register_into(tools)
        assert [a.name for a in adapters] == ["remote.echo"]
        assert [t.name for t in tools.registered] == ["remote.echo"]

        result = tools.registered[0].run(msg="hello")
        assert result.ok is True
        assert result.data == {"echo": "hello"}
        assert result.meta["mcp"]["text"] == "hello"
        assert result.meta["mcp"]["structuredContent"] == {"echo": "hello"}
        assert _HttpMcpHandler.seen[-1]["method"] == "tools/call"
        assert any(item["method"] == "initialize" for item in _HttpMcpHandler.seen)
        assert any(item["method"] == "tools/call" for item in _HttpMcpHandler.seen)
        assert all("text/event-stream" in item["accept"] for item in _HttpMcpHandler.seen)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_adapter_uses_remote_tool_name() -> None:
    stub = _StubClient()
    a = McpToolAdapter(stub, "remote.echo", {}, "echo")
    res = a.run(msg="hello")
    assert res.ok is True
    assert stub.calls == [("echo", {"msg": "hello"})]


def test_registry_close_closes_all_clients() -> None:
    r = McpRegistry()
    s1, s2 = _StubClient(), _StubClient()
    r.add("a", s1); r.add("b", s2)
    r.close()
    assert s1.closed and s2.closed


# ----- McpToolAdapter ----------------------------------------------------
def test_adapter_returns_ok_result() -> None:
    stub = _StubClient()
    a = McpToolAdapter(stub, "srv.x", {"type": "object"})
    res = a.run(arg=1)
    assert res.ok is True
    assert stub.calls == [("srv.x", {"arg": 1})]


def test_adapter_wraps_call_error() -> None:
    stub = _StubClient(fail_call=True)
    a = McpToolAdapter(stub, "srv.x", {})
    res = a.run()
    assert res.ok is False and "boom" in res.error
