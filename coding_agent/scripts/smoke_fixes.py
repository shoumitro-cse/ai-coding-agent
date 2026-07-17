"""Smoke-test the four fixes: evals package, YAML loader, fixture staging, Planner."""
from __future__ import annotations
import sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

# 1) evals package import
from evals import EvalTask, EvalRunner, Report  # noqa: E402,F401
print("OK: evals package import")

# 2) YAML loader + 3) fixture staging
with tempfile.TemporaryDirectory() as ws:
    runner = EvalRunner.from_yaml_dir(
        tasks_dir=ROOT / "evals" / "tasks",
        agent_factory=lambda d: None,
        workspace_root=Path(ws),
        fixtures_root=ROOT / "evals" / "fixtures",
    )
    ids = [t.id for t in runner._tasks]
    print(f"OK: from_yaml_dir loaded {len(runner._tasks)} tasks: {ids}")
    assert ids == ["001-rename-fn", "002-fix-failing-test"], ids

    for t in runner._tasks:
        target = Path(ws) / t.id
        target.mkdir(exist_ok=True)
        runner._stage_fixtures(t, target)
        files = sorted(p.name for p in target.iterdir())
        print(f"OK: staged {t.id} -> {files}")
        for required in t.expected.get("files_exist", []):
            assert (target / required).is_file(), f"missing {required} in {target}"

# 4) Planner
from agent.llm.base import LLMClient, LLMResponse  # noqa: E402
from agent.core.planner import Planner, Plan  # noqa: E402


class FakeLLM(LLMClient):
    def __init__(self, payload: str) -> None:
        self.payload = payload

    def chat(self, messages, *, tools=None, temperature=0.2, max_tokens=1024):
        return LLMResponse(content=self.payload)


p = Planner(
    FakeLLM('Plan: {"goal": "rename add", "steps": ["edit calc.py", "update main.py", "run tests"]} done.'),
    "Decompose tasks into JSON.",
)
plan = p.make_plan("rename add to sum_two")
assert isinstance(plan, Plan) and len(plan.steps) == 3, plan
print(f"OK: Planner parsed plan steps={plan.steps}")

p2 = Planner(FakeLLM("I cannot help with that."), "x")
fb = p2.make_plan("do thing")
assert fb.steps == ["do thing"], fb
print(f"OK: Planner fallback steps={fb.steps}")

print("\nAll fixes verified.")
