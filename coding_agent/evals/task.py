"""evals/task.py — `EvalTask`. See [plan §15](../plan/15-eval-harness.md).

A task carries a natural-language ``prompt`` plus a small declarative
``expected`` block describing what success looks like. ``grade()`` returns a
score in [0.0, 1.0] over the union of all checks.

Supported check keys:

* ``files_exist:        ["path/a", ...]``   \u2014 repo-relative paths that must exist.
* ``file_contains:      {"path": "needle"}``\u2014 file must include the substring.
* ``transcript_contains: ["s1", ...]``      \u2014 substring(s) anywhere in transcript.
* ``halted: "answered" | "max_steps" | "error"``
* ``min_steps: int`` / ``max_steps: int``
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class EvalTask:
    id:       str
    prompt:   str
    expected: dict       = field(default_factory=dict)
    fixtures: list[str]  = field(default_factory=list)

    # ---------- grading ----------
    def grade(self, transcript: dict, repo_root: Path) -> float:
        checks = self._collect_checks(transcript, repo_root)
        if not checks:
            return 1.0  # no expectations = pass
        passed = sum(1 for ok in checks.values() if ok)
        return passed / len(checks)

    def explain(self, transcript: dict, repo_root: Path) -> dict:
        return self._collect_checks(transcript, repo_root)

    # ---------- internals ----------
    def _collect_checks(self, transcript: dict, repo_root: Path) -> dict[str, bool]:
        checks: dict[str, bool] = {}
        exp = self.expected or {}

        for rel in exp.get("files_exist", []) or []:
            checks[f"exists:{rel}"] = (repo_root / rel).is_file()

        for rel, needle in (exp.get("file_contains") or {}).items():
            p = repo_root / rel
            checks[f"contains:{rel}"] = p.is_file() and needle in p.read_text(
                encoding="utf-8", errors="replace"
            )

        flat = self._flatten(transcript)
        for needle in exp.get("transcript_contains", []) or []:
            checks[f"transcript:{needle[:30]}"] = needle in flat

        if "halted" in exp:
            checks[f"halted={exp['halted']}"] = transcript.get("halted") == exp["halted"]

        steps = int(transcript.get("steps", 0))
        if "min_steps" in exp:
            checks[f"min_steps>={exp['min_steps']}"] = steps >= int(exp["min_steps"])
        if "max_steps" in exp:
            checks[f"max_steps<={exp['max_steps']}"] = steps <= int(exp["max_steps"])
        return checks

    @staticmethod
    def _flatten(transcript: dict) -> str:
        parts: list[str] = [str(transcript.get("final", ""))]
        for entry in transcript.get("tool_log", []) or []:
            parts.append(str(entry))
        return "\n".join(parts)
