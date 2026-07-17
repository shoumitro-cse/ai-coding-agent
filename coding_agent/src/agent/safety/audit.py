"""safety/audit.py — `AuditLog` (plan §8 step 4).

Append-only JSONL of every gate decision.  The agent *must* be able to
prove what it tried to do, even when it was denied.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from threading import Lock
from typing import Any


class AuditLog:
    """Append-only JSONL log of safety-gate decisions."""

    def __init__(self, path: str | Path = ".agent/audit.jsonl") -> None:
        self.path = Path(path)
        self._lock = Lock()
        self._ensure_dir()

    def _ensure_dir(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass

    def record(self, tool: str, args: Any, decision: str,
               reason: str = "") -> None:
        rec = {
            "ts":       time.time(),
            "tool":     tool,
            "args":     self._safe(args),
            "decision": decision,
            "reason":   reason,
        }
        line = json.dumps(rec, ensure_ascii=False)
        with self._lock:
            try:
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
            except OSError:
                # Audit writes must never crash the agent loop.
                return

    @staticmethod
    def _safe(args: Any) -> Any:
        try:
            json.dumps(args)
            return args
        except TypeError:
            return repr(args)
