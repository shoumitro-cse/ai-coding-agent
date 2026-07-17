"""core/planner.py — `Planner` (plan section 22).

Run-time state diagram (ASCII):

  Planning path — `Planner.make_plan(task)` / `decompose(task)`:

      caller (e.g. AgentLoop or PlanExecutor)
              |
              v
      +--------------------------+      Message(system=_prompt)
      |  build chat messages     |      Message(user=task)
      +-------------+------------+
                    |
                    v
      +--------------------------+      temperature=0.0
      |  llm.chat(...)           |      max_tokens=512
      +-------------+------------+      (any exception → text="")
                    |
                    v
      +--------------------------+      regex {.*} → json.loads
      |  _parse(text, fallback)  |      prefer 'subtasks', else
      |                          |      legacy 'steps'
      +-------------+------------+
            |              |
       parsed ok       parse fails / empty
            |              |
            v              v
      Plan(task, goal,   Plan(task=task, goal=task,
           subtasks=[..])     steps=[task])    ← single-step fallback
            |              |
            +-------+------+
                    |
                    v
              return Plan
              (Plan.__post_init__ syncs goal↔task and
               subtasks↔steps in both directions, assigns id)

  Execution path — `PlanExecutor.execute(plan)`:

      execute(plan)
            |
            v
      +--------------------------+   errors
      | PlanValidator.validate   |─────────► failed_at = "validation"
      |  - non-empty subtasks    |          return False
      |  - unique ids            |
      |  - deps refer to ids     |
      |  - DFS cycle check       |
      +-------------+------------+
                    | ok
                    v
      +--------------------------+      Kahn-ish DFS topo sort
      | topological_sort(plan)   |      respecting `blocking`
      +-------------+------------+
                    |
                    v
      +==========================+ ◄─── for each SubTask in order ───┐
      |  agent = agent_factory() |                                   |
      |  ok = _run_one(agent,sub)|   agent.run(sub.title)            |
      |   - dict → success flag  |                                   |
      |   - bool → as-is         |                                   |
      |   - else → True          |                                   |
      +-------------+------------+                                   |
            |                |                                       |
         ok=True          ok=False                                   |
            |                |                                       |
            v                v                                       |
      completed.append   failed_at = sub.id                          |
            |            return False                                |
            └────────────► next SubTask ──────────────────────────────┘
                                |
                                v
                        return True (all done)

Optional / default-constructed collaborators:

  Planner
    llm             LLMClient            required; called once per make_plan
    planner_prompt  str | None           defaults to module-level
                                         _DEFAULT_PROMPT
    validator       PlanValidator|None   default-constructed if omitted

  PlanExecutor
    agent_factory   Callable[[], Any]    required; called per sub-task,
                                         the returned object should expose
                                         `.run(title) -> bool|dict|None`
    validator       PlanValidator|None   default-constructed if omitted

  PlanValidator
    (no collaborators; pure structural checks)

  SubTask / Plan dataclasses
    SubTask.id              str          auto if omitted via Plan sync
    SubTask.description     str  = ""
    SubTask.files_touched   list[str]    default []
    SubTask.acceptance_test str  = ""
    SubTask.blocking        list[str]    default []  (deps on earlier ids)
    Plan.id                 str          uuid4()[:8] in __post_init__
    Plan.task / goal        str          mirrored if either is empty
    Plan.subtasks / steps   lists        derived from each other when one
                                         side is empty

State carried on PlanExecutor between calls:
    completed       list[str]            ids of sub-tasks that succeeded
    failed_at       str | None           "validation" or the sub-task id
                                         that failed; reset on each
                                         execute()
"""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from agent.llm.base import LLMClient, Message


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class SubTask:
    id:              str
    title:           str
    description:     str = ""
    files_touched:   list[str] = field(default_factory=list)
    acceptance_test: str = ""
    blocking:        list[str] = field(default_factory=list)


@dataclass
class Plan:
    # §22 fields
    id:       str = ""
    task:     str = ""
    subtasks: list[SubTask] = field(default_factory=list)
    # legacy fields kept so existing callers keep working
    goal:     str = ""
    steps:    list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.goal and self.task:
            self.goal = self.task
        if not self.steps and self.subtasks:
            self.steps = [s.title for s in self.subtasks]
        if self.steps and not self.subtasks:
            self.subtasks = [
                SubTask(id=f"s{i}", title=str(t))
                for i, t in enumerate(self.steps, start=1)
            ]
        if not self.id:
            self.id = uuid.uuid4().hex[:8]


# ---------------------------------------------------------------------------
# Validator
# ---------------------------------------------------------------------------
class PlanValidator:
    """Validate plan structure: no cycles, dependencies refer to real ids."""

    def validate(self, plan: Plan) -> list[str]:
        errors: list[str] = []
        if not plan.subtasks:
            errors.append("plan has no sub-tasks")
            return errors

        ids = {s.id for s in plan.subtasks}
        if len(ids) != len(plan.subtasks):
            errors.append("duplicate sub-task ids")

        for s in plan.subtasks:
            for dep in s.blocking:
                if dep not in ids:
                    errors.append(f"unknown dep {dep!r} in sub-task {s.id}")

        # Cycle check via DFS.
        WHITE, GRAY, BLACK = 0, 1, 2
        colour = {s.id: WHITE for s in plan.subtasks}
        by_id = {s.id: s for s in plan.subtasks}

        def visit(sid: str) -> bool:
            colour[sid] = GRAY
            for dep in by_id[sid].blocking:
                if dep not in colour:
                    continue
                if colour[dep] == GRAY:
                    return True
                if colour[dep] == WHITE and visit(dep):
                    return True
            colour[sid] = BLACK
            return False

        for sid in list(colour):
            if colour[sid] == WHITE and visit(sid):
                errors.append("plan has dependency cycle")
                break
        return errors

    def topological_sort(self, plan: Plan) -> list[SubTask]:
        by_id = {s.id: s for s in plan.subtasks}
        seen: set[str] = set()
        out: list[SubTask] = []

        def visit(s: SubTask) -> None:
            if s.id in seen:
                return
            for dep in s.blocking:
                if dep in by_id:
                    visit(by_id[dep])
            seen.add(s.id)
            out.append(s)

        for s in plan.subtasks:
            visit(s)
        return out


# ---------------------------------------------------------------------------
# Executor
# ---------------------------------------------------------------------------
class PlanExecutor:
    """Run each sub-task in topological order via a caller-supplied agent."""

    def __init__(
        self,
        agent_factory: Callable[[], Any],
        validator: PlanValidator | None = None,
    ) -> None:
        self._factory = agent_factory
        self._validator = validator or PlanValidator()
        self.completed: list[str] = []
        self.failed_at: str | None = None

    def execute(self, plan: Plan) -> bool:
        errors = self._validator.validate(plan)
        if errors:
            self.failed_at = "validation"
            return False
        self.completed.clear()
        self.failed_at = None
        for sub in self._validator.topological_sort(plan):
            agent = self._factory()
            ok = self._run_one(agent, sub)
            if not ok:
                self.failed_at = sub.id
                return False
            self.completed.append(sub.id)
        return True

    @staticmethod
    def _run_one(agent: Any, sub: SubTask) -> bool:
        if hasattr(agent, "run"):
            try:
                result = agent.run(sub.title)
            except Exception:
                return False
            if isinstance(result, dict):
                return bool(result.get("success", True))
            if isinstance(result, bool):
                return result
            return True
        return True


# ---------------------------------------------------------------------------
# Planner orchestrator
# ---------------------------------------------------------------------------
_DEFAULT_PROMPT = """You are a senior engineer planning a multi-file change.
Output ONLY JSON: an object with a list of sub-tasks.
Each sub-task: {"id","title","description","files_touched","acceptance_test","blocking"}
Keep sub-tasks small (one logical change each).
Order them by dependency (blocking[] points to earlier ids).
"""


class Planner:
    """Call an LLM to produce a structured plan of sub-tasks.

    Example CLI use::

        agent_run --planner --max-steps 4 \
          "Use rag_search to find where CrossEncoderReranker is applied, then quote the line."

    The quoted CLI text is passed into ``make_plan(task)`` as ``task``.
    Example parsed output::

        Plan(
            id="2139d833",
            task="Quote the line where CrossEncoderReranker is applied.",
            goal="Quote the line where CrossEncoderReranker is applied.",
            subtasks=[
                SubTask(
                    id="s1",
                    title="Use rag_search to find instances of CrossEncoderReranker.",
                ),
                SubTask(
                    id="s2",
                    title="Extract the relevant snippet from results[*].text.",
                    blocking=["s1"],
                ),
            ],
            steps=[
                "Use rag_search to find instances of CrossEncoderReranker.",
                "Extract the relevant snippet from results[*].text.",
            ],
        )
    """

    def __init__(
        self,
        llm: LLMClient,
        planner_prompt: str | None = None,
        *,
        validator: PlanValidator | None = None,
    ) -> None:
        self._llm = llm
        self._prompt = planner_prompt or _DEFAULT_PROMPT
        self.validator = validator or PlanValidator()

    # ---- public API ----------------------------------------------------
    def make_plan(self, task: str) -> Plan:
        messages = [
            Message(role="system", content=self._prompt),
            Message(role="user",   content=task),
        ]
        try:
            resp = self._llm.chat(messages, temperature=0.0, max_tokens=2048)
            text = getattr(resp, "content", "") or ""
        except Exception as e:
            print(f"\n\nPlanner encountered an error:\n{e}\n")
            text = ""
        return self._parse(text, fallback_goal=task)

    def decompose(self, task: str) -> Plan:
        return self.make_plan(task)

    # ---- parsing -------------------------------------------------------
    @staticmethod
    def _parse(text: str, *, fallback_goal: str) -> Plan:
        match = re.search(r"\{.*\}", text or "", re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
                goal = str(data.get("goal") or data.get("task") or fallback_goal).strip() or fallback_goal
                # Prefer §22 'subtasks'; fall back to legacy 'steps'.
                raw_subs = data.get("subtasks")
                if isinstance(raw_subs, list) and raw_subs:
                    subs = [Planner._subtask_from(s, idx=i) for i, s in enumerate(raw_subs, start=1)]
                    subs = [s for s in subs if s is not None]
                    if subs:
                        return Plan(task=goal, goal=goal, subtasks=subs)
                steps_raw = data.get("steps")
                if isinstance(steps_raw, list):
                    steps = [str(s).strip() for s in steps_raw if str(s).strip()]
                    if steps:
                        return Plan(task=goal, goal=goal, steps=steps)
            except (json.JSONDecodeError, TypeError, ValueError):
                pass
        return Plan(task=fallback_goal, goal=fallback_goal,
                    steps=[fallback_goal])

    @staticmethod
    def _subtask_from(s: Any, *, idx: int) -> SubTask | None:
        if not isinstance(s, dict):
            return None
        title = str(s.get("title") or s.get("name") or "").strip()
        if not title:
            return None
        blocking_raw = s.get("blocking") or []
        if isinstance(blocking_raw, str):
            blocking = [blocking_raw]
        else:
            blocking = [str(b) for b in blocking_raw]
        files = s.get("files_touched") or s.get("files") or []
        if isinstance(files, str):
            files = [files]
        return SubTask(
            id=str(s.get("id") or f"s{idx}"),
            title=title,
            description=str(s.get("description") or s.get("rationale") or ""),
            files_touched=[str(f) for f in files],
            acceptance_test=str(s.get("acceptance_test") or s.get("acceptance") or ""),
            blocking=blocking,
        )


__all__ = [
    "SubTask", "Plan", "PlanValidator", "PlanExecutor", "Planner",
]
