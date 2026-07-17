"""evals/runner.py — `EvalRunner`. See [plan \u00a715](../plan/15-eval-harness.md).

Runs each task in an isolated repo dir (copying ``fixtures``), invokes the
agent in-process via ``AgentLoop``, grades, and returns aggregate stats.
"""
from __future__ import annotations

import shutil
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from evals.task import EvalTask

try:
    import yaml  # type: ignore
except ImportError:                          # pragma: no cover
    yaml = None  # type: ignore


@dataclass
class TaskOutcome:
    id:        str
    score:     float
    halted:    str
    steps:     int
    elapsed_s: float
    error:     str | None = None
    checks:    dict       | None = None


class EvalRunner:
    """Runs ``EvalTask``s against a factory that builds a fresh agent in a
    given workspace.

    ``agent_factory(workspace_dir: Path) -> AgentLoop``  must return a loop whose
    ``run(prompt)`` produces a ``LoopResult`` with ``.final/.steps/.tool_log/.halted``.
    """

    def __init__(
        self,
        tasks:           list[EvalTask],
        agent_factory:   Callable[[Path], object],
        workspace_root:  Path,
        fixtures_root:   Path | None = None,
    ) -> None:
        self._tasks    = tasks
        self._factory  = agent_factory
        self._ws_root  = Path(workspace_root)
        self._fix_root = Path(fixtures_root) if fixtures_root else None
        self._ws_root.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_yaml_dir(
        cls,
        tasks_dir:      Path,
        agent_factory:  Callable[[Path], object],
        workspace_root: Path,
        fixtures_root:  Path | None = None,
    ) -> "EvalRunner":
        """Build a runner by loading every ``*.yaml`` under ``tasks_dir`` into
        ``EvalTask`` instances. Requires ``pyyaml``.
        """
        if yaml is None:
            raise RuntimeError("PyYAML is required for from_yaml_dir(); pip install pyyaml")
        tasks_dir = Path(tasks_dir)
        tasks: list[EvalTask] = []
        for p in sorted(tasks_dir.glob("*.yaml")):
            data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            tasks.append(EvalTask(**data))
        return cls(tasks, agent_factory, workspace_root, fixtures_root)

    def run_all(self) -> dict:
        outcomes: list[TaskOutcome] = [self._run_one(t) for t in self._tasks]
        n = len(outcomes)
        passed = sum(1 for o in outcomes if o.score >= 1.0)
        partial = sum(o.score for o in outcomes)
        return {
            "n":         n,
            "passed":    passed,
            "pass_rate": (passed / n) if n else 0.0,
            "avg_score": (partial / n) if n else 0.0,
            "outcomes":  [asdict(o) for o in outcomes],
        }

    # ---------- internals ----------
    def _run_one(self, task: EvalTask) -> TaskOutcome:
        ws = self._ws_root / task.id
        if ws.exists():
            shutil.rmtree(ws)
        ws.mkdir(parents=True)
        self._stage_fixtures(task, ws)

        t0 = time.time()
        try:
            loop = self._factory(ws)
            result = loop.run(task.prompt)
            transcript = {
                "final":    getattr(result, "final", ""),
                "steps":    getattr(result, "steps", 0),
                "tool_log": getattr(result, "tool_log", []),
                "halted":   getattr(result, "halted", "error"),
            }
            score  = task.grade(transcript, ws)
            checks = task.explain(transcript, ws)
            return TaskOutcome(
                id=task.id, score=score, halted=transcript["halted"],
                steps=transcript["steps"], elapsed_s=time.time() - t0, checks=checks,
            )
        except Exception as e:                       # noqa: BLE001
            return TaskOutcome(
                id=task.id, score=0.0, halted="error", steps=0,
                elapsed_s=time.time() - t0,
                error=f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}",
            )

    def _stage_fixtures(self, task: EvalTask, ws: Path) -> None:
        """Copy each fixture into the workspace.

        Convention: a fixture entry like ``"001-rename-fn"`` resolves to
        ``fixtures_root/001-rename-fn/``; its *contents* are copied into ``ws``
        (so ``calc.py`` lands at ``ws/calc.py``, not ``ws/001-rename-fn/calc.py``).
        Plain files are copied to ``ws`` preserving their relative name.
        """
        if not task.fixtures or self._fix_root is None:
            return
        for rel in task.fixtures:
            src = self._fix_root / rel
            if src.is_dir():
                shutil.copytree(src, ws, dirs_exist_ok=True)
            elif src.is_file():
                dst = ws / src.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
