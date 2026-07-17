# 15. Eval harness → regression tests for the agent itself

> **Class contract** (see [README → OOP requirements](README.md#oop-requirements))
>
> | File | Class | Notes |
> |---|---|---|
> | `evals/harness.py` | `EvalTask` | yaml-loaded spec (repo fixture, prompt, success check) |
> | `evals/harness.py` | `EvalRunner` | `__init__(agent_factory: Callable[[], CLI])`, `.run_all() -> Report` |
>
> Lives outside `src/agent/` so evals never block unit tests.

The agent is non-deterministic. The only way to know if a prompt
change, model swap, or tool refactor made things better is to run it
against a fixed set of tasks and grade the output.

> Related: [4. Patch editing](04-patch-editing.md), [14. Telemetry & cost](14-telemetry.md)

```text
Eval set (N tasks)
  ↓
For each task:
   - copy fixture repo to /tmp
   - run agent_loop(task)
   - run task's grader (tests / file diff / LLM judge)
  ↓
Score: pass_rate, avg_cost_usd, avg_attempts, avg_latency
  ↓
Compare against baseline → ship or rollback
```

## 15.1 Eval task format

One JSON file per task.

```json
{
  "id": "fix-off-by-one-001",
  "fixture": "fixtures/calculator",
  "task": "The `divide` function returns the wrong result when b == 0. Make it raise ValueError.",
  "grader": {
    "type": "pytest",
    "cmd": ["pytest", "-q", "tests/test_divide.py"]
  },
  "max_cost_usd": 0.20,
  "max_attempts": 3
}
```

Grader types:

```text
- pytest      → exit code 0 == pass
- file_diff   → expected.patch must apply cleanly to result
- llm_judge   → "did the change satisfy the task?" prompted to a strong model
- script      → arbitrary shell command, exit 0 == pass
```

## 15.2 Runner

```python
import json, shutil, tempfile
from pathlib import Path


class EvalRunner:
    def __init__(self, agent_loop):
        self._agent_loop = agent_loop

    def run(self, task_path: str) -> dict:
        task = json.loads(Path(task_path).read_text())
        workdir = tempfile.mkdtemp(prefix="eval-")
        shutil.copytree(task["fixture"], workdir, dirs_exist_ok=True)

        t0 = time.time()
        result = self._agent_loop(task["task"], workdir,
                                  max_retries=task["max_attempts"])
        latency_s = time.time() - t0

        if task["grader"]["type"] == "pytest":
            graded = subprocess.run(task["grader"]["cmd"], cwd=workdir,
                                    capture_output=True, text=True)
            passed = graded.returncode == 0
        else:
            passed = False  # implement other graders

        return {
            "id": task["id"],
            "passed": passed,
            "attempts": result.get("attempts"),
            "latency_s": latency_s,
            "workdir": workdir,
        }
```

## 15.3 Aggregate report

```python
class EvalSuite:
    def __init__(self, runner: EvalRunner, eval_dir: str = "evals/"):
        self.runner, self.eval_dir = runner, Path(eval_dir)

    def run(self) -> list[dict]:
        results = [self.runner.run(str(p)) for p in self.eval_dir.glob("*.json")]
        passed = sum(r["passed"] for r in results)
        print(f"{passed}/{len(results)} passed ({passed/len(results):.0%})")
        print(f"avg attempts: {sum(r['attempts'] or 0 for r in results)/len(results):.1f}")
        return results
```

## 15.4 Suggested starter eval set

```text
- fix-off-by-one-001        → tiny bug fix, single function
- add-cli-flag-002          → add `--json` flag to existing CLI
- rename-symbol-003         → rename across 5+ files (tests AST + RAG)
- new-endpoint-004          → add a route + tests
- refactor-extract-005      → extract a method, no behavior change
- security-fix-006          → patch SQL injection (tests safety prompt)
- doc-update-007            → README change only (tests no-test-needed path)
- multi-file-008            → coordinated change across 3 files
```

## 15.5 Pitfalls

```text
- Flaky models               → run each task N=3 times, report pass-rate
- Eval contamination         → never include eval fixtures in your RAG corpus
- Grading by LLM             → use a STRONGER model than the one being graded
- Cost blow-up               → cap per-task cost; abort if exceeded
- "Looks right" fallacy      → file_diff is stricter than llm_judge; prefer it
```

## Coding steps (class-based reference implementation)

**Default = free / offline:** local JSONL eval set
(`evals/<suite>.jsonl`) + LLM-as-judge using the free `LocalLLMClient`
(qwen2.5-coder:7b judges its own runs cheaply; for higher fidelity
swap to a strong model via `ModelRouter`). File-diff and exit-code
scorers need no LLM at all. Paid swap = OpenAI Evals / Braintrust /
LangSmith via the same `EvalReporter` ABC.

Evaluation is **five cooperating classes** behind a single
`EvalRunner.run(suite)` entry point.

### Step 0 — dataclasses

```python
@dataclass
class EvalCase:
    id:            str
    prompt:        str
    fixture_repo:  str | None = None       # path to a sandbox fixture
    gold_paths:    list[str] = field(default_factory=list)
    expected_diff: str | None = None
    rubric:        str | None = None       # for llm_judge

@dataclass
class EvalResult:
    case_id:    str
    passed:     bool
    score:      float
    duration_s: float
    output:     str
    judge_notes: str = ""

@dataclass
class EvalConfig:
    suite:    str
    scorer:   str = "file_diff"        # "file_diff" | "exit_code" | "llm_judge" | "recall_at_k"
    judge_model: str | None = None     # None → use base LocalLLMClient
    parallel: int = 1
```

### Step 1 — `EvalLoader`

```python
class EvalLoader:
    """Read JSONL eval suite from disk; yield EvalCase."""
    def load(self, suite: str) -> list[EvalCase]: ...
```

### Step 2 — `Scorer` ABC + concretes

```python
class Scorer(ABC):
    @abstractmethod
    def score(self, case: EvalCase, agent_output: str, repo: str) -> tuple[float, bool, str]: ...

class FileDiffScorer(Scorer):
    """Compare working tree against expected_diff (strictest)."""
class ExitCodeScorer(Scorer):
    """Run the case's test_cmd; pass iff exit==0."""
class LlmJudgeScorer(Scorer):
    """Free default — uses LocalLLMClient with the case's rubric."""
    def __init__(self, llm: LLMClient): self.llm = llm
class RecallAtKScorer(Scorer):
    """For RAG suites: retrieved gold_paths in top-k."""
```

### Step 3 — `EvalReporter` ABC + concretes

```python
class EvalReporter(ABC):
    @abstractmethod
    def write(self, results: list[EvalResult]) -> None: ...

class JsonlReporter(EvalReporter):
    """Default — free, append-only JSONL."""
class BraintrustReporter(EvalReporter):  ...   # opt-in, paid
class LangsmithReporter(EvalReporter):   ...   # opt-in, paid
```

### Step 4 — `EvalRunner` (orchestrator)

```python
class EvalRunner:
    """Compose loader + scorer + reporter; spawn one sandboxed agent per case."""
    def __init__(self, cfg: EvalConfig, *, agent_factory, sandbox: Sandbox,
                 scorer: Scorer, reporter: EvalReporter):
        self.cfg, self.factory = cfg, agent_factory
        self.sandbox, self.scorer, self.reporter = sandbox, scorer, reporter
        self.loader = EvalLoader()
    def run(self, suite: str) -> list[EvalResult]: ...
    def regression(self, baseline: str) -> dict: ...
```

### Step 5 — wire it up

```python
# eval mode is its own CLI subcommand, but the wiring still lives in CLI.__init__
scorer: Scorer
if   self._cfg.eval.scorer == "file_diff":   scorer = FileDiffScorer()
elif self._cfg.eval.scorer == "exit_code":   scorer = ExitCodeScorer()
elif self._cfg.eval.scorer == "llm_judge":   scorer = LlmJudgeScorer(self.base_llm)   # default LocalLLMClient
elif self._cfg.eval.scorer == "recall_at_k": scorer = RecallAtKScorer(self.rag_pipeline)

reporter: EvalReporter = JsonlReporter(".agent/evals")           # default — free
self.eval_runner = EvalRunner(
    cfg            = self._cfg.eval,
    agent_factory  = lambda: AgentLoop(self.base_llm, self.tools, self.safety),
    sandbox        = self._build_sandbox(),                       # default LocalSandbox (§11)
    scorer         = scorer,
    reporter       = reporter,
)
```

### Class-responsibility cheatsheet

| Class               | Owns                                  | Swap when                          |
|---------------------|---------------------------------------|------------------------------------|
| `EvalCase`/`EvalResult` | Wire format                       | Schema versioning                  |
| `EvalLoader`        | JSONL on disk                         | Pull from a service                |
| `Scorer` (ABC)      | One scoring policy                    | Add a metric                       |
| `FileDiffScorer`    | Strictest — byte-level diff equality  | — default for codegen              |
| `LlmJudgeScorer`    | LocalLLMClient rubric grading         | Use stronger judge for fidelity    |
| `EvalReporter` (ABC)| Where results go                      | Add a backend                      |
| `JsonlReporter`     | Free default                          | —                                  |
| `EvalRunner`        | Orchestrate suite → results           | Multi-suite parallel CI            |

### Class diagram

```text
             ┌────────────────┐
             │   EvalRunner    │  ── run(suite) → results
             └─┬────┬─────┬─────┬───┘
               │    │     │     │
               ▼    ▼     ▼     ▼
        ┌────────┐ ┌────────┐ ┌────────┐ ┌─────────┐
        │ Eval   │ │ Sandbox│ │ Scorer │ │ Reporter│
        │ Loader │ │ (§11) │ │ (ABC)  │ │ (ABC)   │
        └────────┘ └────────┘ └────────┘ └─────────┘
                                  │         │
                                  ▼         ▼
                            FileDiff/ExitCode/   Jsonl (free)
                            LlmJudge (free local)/  Braintrust/Langsmith (paid)
                            RecallAtK

  Legend:  ◇── owns      one Scorer + one Reporter chosen at boot
```

