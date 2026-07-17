"""core/test_fix.py — `TestFixOrchestrator`. See [plan §Step 8](../../../plan/README.md).

Loop:  pytest  →  if pass: stop  →  else: feed failures to AgentLoop  →  pytest  →  ...
Bounded by `max_retries`; each iteration is logged via `TelemetryLogger`.
"""
from __future__ import annotations

from dataclasses import dataclass

from agent.core.loop import AgentLoop
from agent.sandbox.base import Sandbox
from agent.telemetry.logger import TelemetryLogger


@dataclass
class FixOutcome:
    passed:    bool
    attempts:  int
    summary:   str


class TestFixOrchestrator:
    __test__ = False  # tell pytest this is not a test class despite the name

    def __init__(
        self,
        loop:        AgentLoop,
        sandbox:     Sandbox,
        telemetry:   TelemetryLogger,
        max_retries: int = 3,
        pytest_cmd:  list[str] | None = None,
    ) -> None:
        self._loop       = loop
        self._sb         = sandbox
        self._log        = telemetry
        self._max        = max(1, max_retries)
        self._pytest_cmd = pytest_cmd or ["python", "-m", "pytest", "-q"]

    def run(self, extra_args: list[str] | None = None) -> FixOutcome:
        cmd = list(self._pytest_cmd) + list(extra_args or [])
        for attempt in range(1, self._max + 1):
            res = self._sb.exec(cmd, timeout_sec=300)
            self._log.log("test_fix.pytest", attempt=attempt, exit_code=res.exit_code)
            if res.exit_code == 0:
                return FixOutcome(True, attempt,
                                  f"tests pass after {attempt - 1} fix attempt(s)\n{res.stdout[-500:]}")

            if attempt == self._max:
                return FixOutcome(False, attempt,
                                  f"giving up after {attempt} attempts\n--- pytest stdout ---\n"
                                  f"{res.stdout[-2000:]}\n--- pytest stderr ---\n{res.stderr[-500:]}")

            failures = self._failures(res.stdout, res.stderr)
            task = (
                "The test suite is failing. Read the failing test files and the modules they test, "
                "then use write_file to make the tests pass. Do NOT modify the tests themselves. "
                "Here is the pytest output:\n\n" + failures
            )
            self._log.log("test_fix.dispatch", attempt=attempt, failure_chars=len(failures))
            self._loop.run(task)

        return FixOutcome(False, self._max, "unreachable")

    @staticmethod
    def _failures(stdout: str, stderr: str) -> str:
        # Keep the tail of each stream — failures usually live at the end.
        return ("STDOUT (tail):\n" + stdout[-3000:] + "\n\nSTDERR (tail):\n" + stderr[-1000:])
