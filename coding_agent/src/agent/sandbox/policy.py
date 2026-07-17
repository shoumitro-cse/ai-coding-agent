"""sandbox/policy.py — `SandboxPolicy` (cpu/mem/time/network limits)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SandboxPolicy:
    cpu:        float = 1.0
    memory_mb:  int   = 1024
    timeout_s:  int   = 30
    network:    bool  = False
    pids_limit: int   = 256
    image:      str   = "python:3.12-slim"     # only used by DockerSandbox
