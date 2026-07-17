# 22. Planning & decomposition → break a task before patching

> **Class contract** (see [README → OOP requirements](README.md#oop-requirements))
>
> | File | Class | Notes |
> |---|---|---|
> | `core/planner.py` | `Planner` | `__init__(llm: LLMClient)`, `.decompose(task) -> list[SubTask]` |
>
> Injected into `AgentLoop`; called only for non-trivial tasks.

[Section 9](09-tool-calling.md)'s `agent_step` runs one tool-call loop.
That works for "fix this bug" but loses the plot on "add OAuth
login" — which needs schema changes, route handlers, middleware, tests,
and docs touched in order.

A planner turns the user's task into an ordered sub-task list, runs
each sub-task through the existing edit loop, and only commits when
the **whole plan** passes tests.

> Related: [9. Tool / function calling](09-tool-calling.md), [4. Patch editing](04-patch-editing.md), [17. Model routing](17-model-routing.md)

```text
User task
  ↓
Planner LLM (cheap model)  →  ordered sub-tasks + acceptance test
  ↓
For each sub-task:
   - run agent_step (with the sub-task as the prompt)
   - run scoped tests
   - on fail → retry sub-task; if still failing → abort plan, revert all
  ↓
Run full test suite
  ↓
Approve → commit ALL sub-task diffs as one
Reject → revert everything
```

## 22.1 Plan format

```python
@dataclass
class SubTask:
    id: str
    title: str
    rationale: str
    files_likely_touched: list[str]
    acceptance: str          # "tests/test_oauth.py passes"
    blocking: list[str]      # ids of sub-tasks that must finish first
```

LLM emits JSON, you parse + validate.

## 22.2 Planner prompt

```python
PLAN_SYSTEM = """
You are a senior engineer planning a multi-file change.
Output ONLY JSON: a list of sub-tasks.
Each sub-task: {id, title, rationale, files_likely_touched, acceptance, blocking}
Keep sub-tasks small (one logical change each).
Order them by dependency (blocking[] points to earlier ids).
Acceptance must be a concrete test command or file check.
"""


class Planner:
    def __init__(self, client, models: dict[str, str], *,
                 system: str = PLAN_SYSTEM):
        self.client, self.models, self.system = client, models, system

    def make_plan(self, task: str, repo_summary: str) -> list[SubTask]:
        resp = self.client.messages.create(
            model=self.models["classify"],         # cheap model is fine (see 17)
            system=self.system,
            messages=[{"role": "user",
                       "content": f"Repo:\n{repo_summary}\n\nTask:\n{task}"}],
            max_tokens=2000,
        )
        raw = json.loads(resp.content[0].text)
        return [SubTask(**s) for s in raw]
```

## 22.3 Coordinated multi-file commit

The key invariant: **all sub-tasks succeed or none of them land**.
Implementation: stash before plan, apply per sub-task to a scratch
branch, only fast-forward `HEAD` after the full plan + suite pass.

```python
class PlanRunner:
    def __init__(self, agent_loop, sandbox, sorter: "PlanSorter"):
        self._agent_loop, self.sandbox, self._sorter = agent_loop, sandbox, sorter

    def run(self, plan: list[SubTask], repo_path: str) -> dict:
        # snapshot
        self.sandbox.run(["git", "stash", "--include-untracked"])
        self.sandbox.run(["git", "checkout", "-b", f"agent/plan-{uuid.uuid4().hex[:8]}"])

        completed = []
        for sub in self._sorter.topological_sort(plan):       # respect `blocking`
            result = self._agent_loop(sub.title, repo_path, max_retries=3)
            if not result["success"]:
                # rollback EVERYTHING in this plan
                self.sandbox.run(["git", "checkout", "-"])           # back to original branch
                self.sandbox.run(["git", "branch", "-D", f"agent/plan-..."])
                self.sandbox.run(["git", "stash", "pop"])
                return {"success": False, "failed_at": sub.id, "completed": completed}
            completed.append(sub.id)

        # full suite, not just per-sub-task acceptance
        full = self.sandbox.run(["pytest", "-q"], timeout=600)
        if not full["success"]:
            self.sandbox.run(["git", "checkout", "-"])
            self.sandbox.run(["git", "branch", "-D", f"agent/plan-..."])
            self.sandbox.run(["git", "stash", "pop"])
            return {"success": False, "failed_at": "full-suite",
                    "stderr": full["stderr"]}

        return {"success": True, "completed": completed,
                "branch": f"agent/plan-..."}
```

After success, leave the branch for the user to merge — don't auto-push
to `main` (see [21.](21-system-prompt.md) refusal policy).

## 22.4 Topological sort

```python
class PlanSorter:
    def topological_sort(self, plan: list[SubTask]) -> list[SubTask]:
        by_id = {s.id: s for s in plan}
        seen, out = set(), []
        def visit(s: SubTask):
            if s.id in seen: return
            for dep in s.blocking:
                visit(by_id[dep])
            seen.add(s.id); out.append(s)
        for s in plan: visit(s)
        return out
```

## 22.5 When NOT to plan

```text
- Single-file bug fix       → planner overhead > benefit
- User explicitly says how  → "edit foo.py to do X"; just do it
- Read-only Q&A             → no plan needed
```

Detect via a cheap classifier call: "Does this task need >1 file
edited? yes/no". If no, skip the planner.

## 22.6 Pitfalls

```text
- Plan with cycles                → topological sort dies; validate before run
- Sub-task too vague              → re-prompt: "rewrite as concrete edit"
- Acceptance tests don't exist    → planner must create them as the FIRST
                                    sub-task (test-first)
- Partial completion is shipped   → only commit on FULL success; the branch
                                    pattern above guarantees this
- LLM emits non-JSON              → validate with jsonschema (see 9.2);
                                    on failure ask once more, then abort
- Long plans burn the context     → stream sub-task results into a
                                    rolling summary (see 10.4)
```

## Coding steps (class-based reference implementation)

**Default = free / offline:** single-LLM ReAct loop using
`LocalLLMClient` (the same `_build_llm()` factory from
[README §Final composition](README.md#final-composition-the-wiring)).
Paid upgrade = ToT / GraphPlan with a stronger model via `ModelRouter`
([17](17-model-routing.md)).

Planning is **three cooperating classes** behind a single
`Planner.decompose(task)` entry point.

### Step 0 — dataclasses

```python
@dataclass
class SubTask:
    id:              str
    title:           str
    description:     str
    files_touched:   list[str]
    acceptance_test: str
    blocking:        list[str] = field(default_factory=list)

@dataclass
class Plan:
    id:       str
    task:     str
    subtasks: list[SubTask]
```

### Step 1 — `PlanValidator`

```python
class PlanValidator:
    """Validate plan structure: no cycles, every sub-task has an
    acceptance test, dependencies reference real ids."""
    def validate(self, plan: Plan) -> list[str]: ...
```

### Step 2 — `PlanExecutor`

```python
class PlanExecutor:
    """Run each sub-task in topological order; spawn one agent per task."""
    def __init__(self, agent_factory, validator: PlanValidator):
        self.agent_factory, self.validator = agent_factory, validator
    async def execute(self, plan: Plan) -> bool: ...
```

### Step 3 — `Planner` (orchestrator)

```python
class Planner:
    """Decide if planning is needed, then decompose via the LLM."""
    def __init__(self, llm: LLMClient):
        self.llm        = llm
        self.validator  = PlanValidator()
    def decompose(self, task: str) -> Plan | None:
        """Return Plan; or None when the task is single-file (skip planner)."""
        ...
```

### Step 4 — wire it up

```python
# inside CLI.__init__  (per README §Final composition)
self.planner  = Planner(llm=self.base_llm)            # default LocalLLMClient
self.executor = PlanExecutor(
    agent_factory = lambda: AgentLoop(self.base_llm, self.tools, self.safety),
    validator     = PlanValidator(),
)
```

### Class-responsibility cheatsheet

| Class           | Owns                                  | Swap when                  |
|-----------------|---------------------------------------|----------------------------|
| `SubTask` / `Plan` | Wire format                        | Change persistence format  |
| `PlanValidator` | Cycle / acceptance-test check         | New invariants             |
| `PlanExecutor`  | Topological sub-task scheduling       | Parallel sub-agent fan-out |
| `Planner`       | LLM-driven task decomposition         | ToT / GraphPlan upgrade    |

### Class diagram

```text
      ┌────────────────┐
      │    Planner       │  ── decompose(task)
      └─┬─────────────┘
        │ uses
        ▼
   ┌──────────────────┐      validate()
   │ PlanValidator      │ ◀─────────┐
   └──────────────────┘          │
                              ┌─┴─────────────┐
                              │  PlanExecutor   │
                              │  (topo order)   │ ──▶ AgentLoop per SubTask
                              └────────────────┘

  Legend:  ◇── owns      ──▶ produces
```

