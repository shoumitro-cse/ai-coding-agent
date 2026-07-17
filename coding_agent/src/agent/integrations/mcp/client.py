"""integrations/mcp/client.py — `McpClient` (plan §18).

A minimal Model-Context-Protocol client that speaks JSON-RPC 2.0 over
the server's stdio. We avoid the optional `mcp` SDK so the core agent
stays dependency-free; the wire format is small enough to implement
inline (≈80 LOC).

Lifecycle
---------
1. ``__init__(server_cmd)`` records how to spawn the server.
2. ``list_tools()`` (or any other call) lazily spawns the subprocess,
   sends ``initialize`` + ``tools/list``, and caches both the process
   handle and the tool list.
3. ``call_tool(name, args)`` issues ``tools/call`` and returns the
   structured ``content`` payload from the response.
4. ``close()`` (and the ``__del__`` finaliser) terminate the subprocess.

The class is *not* thread-safe — callers should serialise access from
a single agent loop.
"""
from __future__ import annotations

import json
import subprocess
import threading
import time
from typing import Any

import httpx


class McpClient:
    _PROTOCOL_VERSION = "2025-11-25"
    _CLIENT_INFO = {"name": "agent.coding_agent", "version": "0.1"}

    def __init__(
        self,
        server_cmd: list[str] | str,
        *,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        self._url = server_cmd if isinstance(server_cmd, str) and server_cmd.startswith(("http://", "https://")) else None
        self._cmd = None if self._url is not None else list(server_cmd)
        self._env     = env
        self._cwd     = cwd
        self._timeout = float(timeout)

        self._proc: subprocess.Popen | None = None
        self._http: httpx.Client | None = httpx.Client(timeout=self._timeout) if self._url is not None else None
        self._session_id: str | None = None
        self._next_id = 1
        self._lock = threading.Lock()
        self._tools: list[dict] | None = None
        self._initialized = False

    # ---------- public API ----------

    def list_tools(self) -> list[dict]:
        self._ensure_started()
        if self._tools is not None:
            return self._tools
        resp = self._request("tools/list", {})
        tools = (resp.get("result") or {}).get("tools", [])
        # Normalise to ``{name, description, schema}`` for the adapter.
        normed = []
        for t in tools:
            normed.append({
                "name":        t.get("name", ""),
                "description": t.get("description", ""),
                "schema":      t.get("inputSchema", {}) or {},
            })
        self._tools = normed
        return normed

    def call_tool(self, name: str, args: dict) -> dict:
        self._ensure_started()
        resp = self._request("tools/call",
                             {"name": name, "arguments": dict(args or {})})
        if "error" in resp:
            err = resp["error"]
            raise RuntimeError(
                f"MCP error {err.get('code')}: {err.get('message', 'unknown')}"
            )
        result = resp.get("result", {})
        # MCP wraps tool output in `content: [{type, text}, …]`. Surface
        # both the raw content blocks and a flat `text` for convenience.
        content = result.get("content", [])
        text = "\n".join(
            c.get("text", "") for c in content
            if isinstance(c, dict) and c.get("type") == "text"
        )
        return {
            "content": content,
            "text": text,
            "structuredContent": result.get("structuredContent"),
            "isError": bool(result.get("isError", False)),
        }

    def close(self) -> None:
        if self._http is not None:
            try:
                self._http.close()
            except Exception:
                pass
            self._http = None
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        except Exception:                                   # noqa: BLE001
            pass

    def __del__(self) -> None:                              # pragma: no cover
        try: self.close()
        except Exception: pass

    # ---------- internals ----------

    def _ensure_started(self) -> None:
        if self._url is not None:
            if self._initialized:
                return
            self._http_initialize()
            return
        if self._proc is not None and self._proc.poll() is None:
            if self._initialized:
                return
        else:
            if self._cmd is None:
                raise RuntimeError("McpClient: subprocess command missing.")
            self._proc = subprocess.Popen(
                self._cmd,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=self._env, cwd=self._cwd,
                text=True, encoding="utf-8", bufsize=1,
            )
        # Initialise handshake (only once).
        if not self._initialized:
            self._request("initialize", {
                "protocolVersion": self._PROTOCOL_VERSION,
                "capabilities":    {},
                "clientInfo":      self._CLIENT_INFO,
            })
            # `initialized` is a notification (no response).
            self._send({
                "jsonrpc": "2.0",
                "method":  "notifications/initialized",
                "params":  {},
            })
            self._initialized = True

    def _http_initialize(self) -> None:
        self._http_rpc("initialize", {
            "protocolVersion": self._PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": self._CLIENT_INFO,
        }, set_session=True)
        self._http_notification("notifications/initialized", {})
        self._initialized = True

    def _request(self, method: str, params: dict) -> dict[str, Any]:
        if self._url is not None:
            return self._http_rpc(method, params)
        with self._lock:
            rid = self._next_id
            self._next_id += 1
            self._send({
                "jsonrpc": "2.0", "id": rid,
                "method":  method, "params": params,
            })
            return self._read_until(rid)

    def _http_headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
            "MCP-Protocol-Version": self._PROTOCOL_VERSION,
        }
        if self._session_id:
            headers["MCP-Session-Id"] = self._session_id
        return headers

    def _http_notification(self, method: str, params: dict) -> None:
        if self._http is None or self._url is None:
            raise RuntimeError("McpClient: HTTP client not running.")
        payload = {"jsonrpc": "2.0", "method": method, "params": params}
        resp = self._http.post(self._url, json=payload, headers=self._http_headers())
        if resp.status_code not in {200, 202}:
            raise RuntimeError(f"McpClient: HTTP notification failed ({resp.status_code}).")

    def _http_rpc(self, method: str, params: dict, *, set_session: bool = False) -> dict[str, Any]:
        if self._http is None or self._url is None:
            raise RuntimeError("McpClient: HTTP client not running.")
        rid = self._next_id
        self._next_id += 1
        payload = {"jsonrpc": "2.0", "id": rid, "method": method, "params": params}
        with self._lock:
            request = self._http.build_request("POST", self._url, json=payload, headers=self._http_headers())
            resp = self._http.send(request, stream=True)
            try:
                if set_session:
                    session_id = resp.headers.get("MCP-Session-Id") or resp.headers.get("mcp-session-id")
                    if session_id:
                        self._session_id = session_id
                if resp.status_code >= 400:
                    body = resp.read().decode("utf-8", errors="replace").strip()
                    raise RuntimeError(f"McpClient: HTTP {resp.status_code} from MCP server: {body[:500]}")
                ctype = (resp.headers.get("content-type") or "").lower()
                if "text/event-stream" in ctype:
                    return self._parse_sse_response(resp, rid)
                body = resp.read()
                try:
                    msg = json.loads(body.decode("utf-8"))
                except Exception as e:
                    raise RuntimeError(f"McpClient: invalid JSON response: {e}") from e
                if msg.get("id") != rid:
                    raise RuntimeError(f"McpClient: unexpected response id={msg.get('id')} expected {rid}")
                return msg
            finally:
                resp.close()

    @staticmethod
    def _parse_sse_response(resp: httpx.Response, rid: int) -> dict[str, Any]:
        data_lines: list[str] = []
        event_id: str | None = None
        for raw in resp.iter_lines():
            line = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
            if not line:
                if data_lines:
                    data = "\n".join(data_lines).strip()
                    if data:
                        msg = json.loads(data)
                        if msg.get("id") == rid:
                            return msg
                    data_lines = []
                    event_id = None
                continue
            if line.startswith(":"):
                continue
            if line.startswith("id:"):
                event_id = line[3:].strip() or event_id
                continue
            if line.startswith("data:"):
                data_lines.append(line[5:].lstrip())
                continue
        raise RuntimeError(f"McpClient: no SSE response for id={rid}.")

    def _send(self, msg: dict) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise RuntimeError("McpClient: subprocess not running.")
        line = json.dumps(msg, ensure_ascii=False) + "\n"
        try:
            proc.stdin.write(line)
            proc.stdin.flush()
        except (BrokenPipeError, ValueError) as e:
            raise RuntimeError(f"McpClient: server pipe closed ({e}).") from e

    def _read_until(self, rid: int) -> dict[str, Any]:
        proc = self._proc
        if proc is None or proc.stdout is None:
            raise RuntimeError("McpClient: subprocess not running.")
        deadline = time.monotonic() + self._timeout
        while True:
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"McpClient: no response for id={rid} in {self._timeout}s."
                )
            line = proc.stdout.readline()
            if not line:
                # EOF or process died.
                if proc.poll() is not None:
                    err = ""
                    if proc.stderr is not None:
                        try: err = proc.stderr.read() or ""
                        except Exception: pass               # noqa: BLE001
                    raise RuntimeError(
                        f"McpClient: server exited (rc={proc.returncode}). "
                        f"stderr: {err.strip()[:500]}"
                    )
                continue
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue                                   # ignore non-JSON noise
            if msg.get("id") == rid:
                return msg
            # Notifications / unrelated responses are dropped.
