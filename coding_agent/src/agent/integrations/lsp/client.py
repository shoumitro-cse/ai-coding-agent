"""integrations/lsp/client.py — `LspClient` (plan §19).

Minimal LSP client speaking JSON-RPC 2.0 over the language server's
stdio. Like `McpClient` we avoid the optional `pygls` dependency: LSP
framing is just ``Content-Length: N\\r\\n\\r\\n`` followed by JSON.

Supported subset (enough to power `LspEnricher`):

* ``initialize``      / ``initialized``
* ``textDocument/didOpen``
* ``textDocument/hover``
* ``textDocument/definition``
* ``shutdown``        / ``exit``

Spawn examples
--------------
* Python : ``["pyright-langserver", "--stdio"]``
* TS/JS  : ``["typescript-language-server", "--stdio"]``
* Go     : ``["gopls"]``

The class is *not* thread-safe.
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote
from urllib.request import url2pathname


class LspClient:
    def __init__(
        self,
        server_cmd: list[str],
        *,
        root_uri: str | None = None,
        timeout: float = 15.0,
    ) -> None:
        self._cmd      = list(server_cmd)
        self._root_uri = root_uri or LspUri.path_to_uri(os.getcwd())
        self._timeout  = float(timeout)

        self._proc: subprocess.Popen | None = None
        self._next_id = 1
        self._lock = threading.Lock()
        self._initialized = False
        self._opened: set[str] = set()

    # ---------- public API ----------

    def hover(self, path: str, line: int, col: int) -> dict:
        self._ensure_started()
        uri = self._open(path)
        resp = self._request("textDocument/hover", {
            "textDocument": {"uri": uri},
            "position":     {"line": int(line), "character": int(col)},
        })
        return (resp.get("result") or {}) or {}

    def definition(self, path: str, line: int, col: int) -> list[dict]:
        self._ensure_started()
        uri = self._open(path)
        resp = self._request("textDocument/definition", {
            "textDocument": {"uri": uri},
            "position":     {"line": int(line), "character": int(col)},
        })
        result = resp.get("result")
        if result is None:
            return []
        # LSP returns either Location, Location[], or LocationLink[].
        if isinstance(result, dict):
            return [result]
        return list(result)

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            try:
                self._notify("shutdown", {})
                self._notify("exit", {})
            except Exception:                               # noqa: BLE001
                pass
            try: proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired: proc.kill()
        except Exception:                                   # noqa: BLE001
            try: proc.kill()
            except Exception: pass

    def __del__(self) -> None:                              # pragma: no cover
        try: self.close()
        except Exception: pass

    # ---------- internals ----------

    def _ensure_started(self) -> None:
        if self._proc is not None and self._proc.poll() is None and self._initialized:
            return
        if self._proc is None or self._proc.poll() is not None:
            self._proc = subprocess.Popen(
                self._cmd,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        self._request("initialize", {
            "processId":    os.getpid(),
            "rootUri":      self._root_uri,
            "capabilities": {},
            "clientInfo":   {"name": "agent.coding_agent", "version": "0.1"},
        })
        self._notify("initialized", {})
        self._initialized = True

    def _open(self, path: str) -> str:
        p = str(Path(path).resolve())
        uri = LspUri.path_to_uri(p)
        if uri in self._opened:
            return uri
        try:
            text = Path(p).read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = ""
        self._notify("textDocument/didOpen", {
            "textDocument": {
                "uri": uri, "languageId": LspUri.guess_lang(p),
                "version": 1, "text": text,
            }
        })
        self._opened.add(uri)
        return uri

    def _request(self, method: str, params: dict) -> dict[str, Any]:
        with self._lock:
            rid = self._next_id
            self._next_id += 1
            self._send({
                "jsonrpc": "2.0", "id": rid,
                "method":  method, "params": params,
            })
            return self._read_until(rid)

    def _notify(self, method: str, params: dict) -> None:
        with self._lock:
            self._send({
                "jsonrpc": "2.0", "method": method, "params": params,
            })

    def _send(self, msg: dict) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise RuntimeError("LspClient: subprocess not running.")
        body = json.dumps(msg, ensure_ascii=False).encode("utf-8")
        header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
        try:
            proc.stdin.write(header + body)
            proc.stdin.flush()
        except (BrokenPipeError, ValueError) as e:
            raise RuntimeError(f"LspClient: server pipe closed ({e}).") from e

    def _read_until(self, rid: int) -> dict[str, Any]:
        deadline = time.monotonic() + self._timeout
        while True:
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"LspClient: no response for id={rid} in {self._timeout}s."
                )
            msg = self._read_message()
            if msg is None:                                 # EOF
                proc = self._proc
                rc = proc.returncode if proc else None
                raise RuntimeError(f"LspClient: server exited (rc={rc}).")
            if msg.get("id") == rid:
                return msg
            # ignore notifications / log messages

    def _read_message(self) -> dict[str, Any] | None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return None
        # Parse `Content-Length: N\r\n` headers, then read N bytes.
        length: int | None = None
        while True:
            line = proc.stdout.readline()
            if not line:
                return None
            line = line.decode("ascii", errors="replace").strip()
            if not line:
                break                                       # end of headers
            if line.lower().startswith("content-length:"):
                try:
                    length = int(line.split(":", 1)[1].strip())
                except ValueError:
                    length = None
        if length is None:
            return None
        body = proc.stdout.read(length)
        if not body:
            return None
        try:
            return json.loads(body.decode("utf-8"))
        except json.JSONDecodeError:
            return None


# ---------- helpers ----------

class LspUri:
    """Static URI / language helpers used by :class:`LspClient` and
    :class:`agent.integrations.lsp.enrich.LspEnricher`."""

    _LANG_BY_EXT = {
        ".py":   "python", ".pyi": "python",
        ".js":   "javascript", ".jsx": "javascriptreact",
        ".ts":   "typescript", ".tsx": "typescriptreact",
        ".go":   "go", ".rs": "rust", ".java": "java",
        ".rb":   "ruby", ".php": "php", ".c": "c", ".h": "c",
        ".cpp":  "cpp", ".cc": "cpp", ".hpp": "cpp",
        ".cs":   "csharp",
    }

    @staticmethod
    def path_to_uri(p: str) -> str:
        p = os.path.abspath(p)
        # Use forward slashes; quote everything except path separators / drive.
        return "file://" + quote(p.replace(os.sep, "/"), safe="/:")

    @staticmethod
    def uri_to_path(uri: str) -> str:
        if uri.startswith("file://"):
            return url2pathname(uri[len("file://"):])
        return uri

    @classmethod
    def guess_lang(cls, path: str) -> str:
        return cls._LANG_BY_EXT.get(Path(path).suffix.lower(), "plaintext")
