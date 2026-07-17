"""Smoke test: load YAML eval tasks and exercise EvalTask.grade()."""
from __future__ import annotations
import sys, tempfile
from pathlib import Path
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evals.task import EvalTask  # noqa: E402

tasks_dir = Path(__file__).resolve().parent.parent / "evals" / "tasks"
yaml_files = sorted(tasks_dir.glob("*.yaml"))
assert yaml_files, f"no yaml under {tasks_dir}"

for p in yaml_files:
    data = yaml.safe_load(p.read_text())
    t = EvalTask(**data)
    print(f"OK  {p.name}  id={t.id!r}  fixtures={t.fixtures}  keys={list(t.expected)}")

    with tempfile.TemporaryDirectory() as td:
        repo = Path(td)
        # stage files so files_exist + file_contains both pass
        for rel, needle in (t.expected.get("file_contains") or {}).items():
            (repo / rel).parent.mkdir(parents=True, exist_ok=True)
            (repo / rel).write_text(needle + "\n")
        for rel in t.expected.get("files_exist", []) or []:
            (repo / rel).parent.mkdir(parents=True, exist_ok=True)
            (repo / rel).touch(exist_ok=True)

        transcript = {
            "final":    " ".join(t.expected.get("transcript_contains", []) or []),
            "steps":    int(t.expected.get("max_steps", 0)),
            "tool_log": [],
            "halted":   t.expected.get("halted", "answered"),
        }
        score = t.grade(transcript, repo)
        explain = t.explain(transcript, repo)
        print(f"    grade={score:.2f}  checks={explain}")
        assert score == 1.0, f"expected full pass, got {score}: {explain}"

print("\nAll YAML eval tasks parse + grade cleanly.")
