"""evals/harness.py — section 15 class harness.

This module adds the plan section 15 class taxonomy on top of the existing
:mod:`evals.runner` machinery without breaking any pre-existing behaviour:

* :class:`EvalCase`, :class:`EvalResult`, :class:`EvalConfig` — dataclasses
* :class:`EvalLoader` — JSONL on disk
* :class:`Scorer` (ABC) + :class:`FileDiffScorer`, :class:`ExitCodeScorer`,
  :class:`LlmJudgeScorer`, :class:`RecallAtKScorer`
* :class:`EvalReporter` (ABC) + :class:`JsonlReporter`,
  :class:`BraintrustReporter`, :class:`LangsmithReporter`
* :class:`EvalRunner` orchestrator with ``run(suite)`` and
  ``regression(baseline)``.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class EvalCase:
    id:            str
    prompt:        str
    fixture_repo:  str | None = None
    gold_paths:    list[str] = field(default_factory=list)
    expected_diff: str | None = None
    rubric:        str | None = None
    test_cmd:      list[str] | None = None  # for ExitCodeScorer


@dataclass
class EvalResult:
    case_id:     str
    passed:      bool
    score:       float
    duration_s:  float
    output:      str = ""
    judge_notes: str = ""


@dataclass
class EvalConfig:
    suite:       str = "default"
    scorer:      str = "file_diff"  # file_diff | exit_code | llm_judge | recall_at_k
    judge_model: str | None = None
    parallel:    int = 1


# ---------------------------------------------------------------------------
# EvalLoader — JSONL on disk
# ---------------------------------------------------------------------------
class EvalLoader:
    """Read JSONL eval suites from disk."""

    def load(self, suite: str | Path) -> list[EvalCase]:
        p = Path(suite)
        if not p.is_file():
            return []
        cases: list[EvalCase] = []
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            cases.append(EvalCase(
                id=str(obj.get("id", "")),
                prompt=str(obj.get("prompt", "")),
                fixture_repo=obj.get("fixture_repo"),
                gold_paths=list(obj.get("gold_paths", []) or []),
                expected_diff=obj.get("expected_diff"),
                rubric=obj.get("rubric"),
                test_cmd=list(obj.get("test_cmd") or []) or None,
            ))
        return cases


# ---------------------------------------------------------------------------
# Scorer ABC + concretes
# ---------------------------------------------------------------------------
class Scorer(ABC):
    @abstractmethod
    def score(self, case: EvalCase, agent_output: str, repo: str
              ) -> tuple[float, bool, str]: ...


class FileDiffScorer(Scorer):
    """Strictest — compare the case's expected_diff text to ``git diff``
    output produced by the agent inside ``repo``. We use a substring
    containment heuristic so whitespace-only deltas don't fail the case.
    """

    def score(self, case: EvalCase, agent_output: str, repo: str
              ) -> tuple[float, bool, str]:
        if case.expected_diff is None:
            return (1.0, True, "no expected_diff")
        try:
            got = subprocess.run(
                ["git", "-C", repo, "diff"],
                capture_output=True, text=True, timeout=30,
            ).stdout
        except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
            return (0.0, False, f"git diff failed: {exc}")
        passed = case.expected_diff.strip() in got
        return (1.0 if passed else 0.0, passed,
                "diff matched" if passed else "diff mismatch")


class ExitCodeScorer(Scorer):
    """Run the case's ``test_cmd`` inside the repo; pass iff exit==0."""

    def __init__(self, timeout_s: int = 60) -> None:
        self.timeout_s = timeout_s

    def score(self, case: EvalCase, agent_output: str, repo: str
              ) -> tuple[float, bool, str]:
        if not case.test_cmd:
            return (0.0, False, "no test_cmd")
        try:
            cp = subprocess.run(
                list(case.test_cmd), cwd=repo,
                capture_output=True, text=True, timeout=self.timeout_s,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
            return (0.0, False, f"exec failed: {exc}")
        passed = cp.returncode == 0
        return (1.0 if passed else 0.0, passed,
                f"exit={cp.returncode}")


class LlmJudgeScorer(Scorer):
    """Free default uses the local LLM client + the case's rubric."""

    def __init__(self, llm) -> None:
        self.llm = llm

    def score(self, case: EvalCase, agent_output: str, repo: str
              ) -> tuple[float, bool, str]:
        from agent.llm.base import Message
        rubric = case.rubric or "Did the assistant satisfy the user's request?"
        prompt = (
            f"Rubric: {rubric}\n\n"
            f"User prompt: {case.prompt}\n\n"
            f"Agent output:\n{agent_output[:4000]}\n\n"
            "Answer with PASS or FAIL on the first line, then a one-line reason."
        )
        try:
            resp = self.llm.chat([Message(role="user", content=prompt)])
        except Exception as exc:
            return (0.0, False, f"judge_error: {exc}")
        text = (getattr(resp, "content", "") or "").strip()
        head = text.splitlines()[0] if text else ""
        passed = head.upper().startswith("PASS")
        return (1.0 if passed else 0.0, passed, text[:200])


class RecallAtKScorer(Scorer):
    """For RAG suites: gold_paths in retrieved top-k."""

    def __init__(self, retriever, k: int = 10) -> None:
        self.retriever = retriever
        self.k = k

    def score(self, case: EvalCase, agent_output: str, repo: str
              ) -> tuple[float, bool, str]:
        if not case.gold_paths:
            return (1.0, True, "no gold_paths")
        try:
            hits = self.retriever.search(case.prompt, k=self.k)
        except Exception as exc:
            return (0.0, False, f"retriever_error: {exc}")
        retrieved = {getattr(h, "path", h.get("path") if isinstance(h, dict) else "")
                     for h in hits}
        gold = set(case.gold_paths)
        recall = len(retrieved & gold) / len(gold)
        return (recall, recall >= 1.0,
                f"recall@{self.k}={recall:.2f}")


# ---------------------------------------------------------------------------
# EvalReporter ABC + concretes
# ---------------------------------------------------------------------------
class EvalReporter(ABC):
    @abstractmethod
    def write(self, results: list[EvalResult]) -> None: ...


class JsonlReporter(EvalReporter):
    """Default — free, append-only JSONL."""

    def __init__(self, path: str | Path) -> None:
        p = Path(path)
        if p.suffix:
            self._path = p
        else:
            p.mkdir(parents=True, exist_ok=True)
            self._path = p / "results.jsonl"
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, results: list[EvalResult]) -> None:
        with self._path.open("a", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps({
                    "case_id":     r.case_id,
                    "passed":      r.passed,
                    "score":       r.score,
                    "duration_s":  r.duration_s,
                    "judge_notes": r.judge_notes,
                }) + "\n")


class BraintrustReporter(EvalReporter):
    """Opt-in paid backend stub."""

    def __init__(self, api_key: str | None = None,
                 project: str | None = None) -> None:
        self.api_key = api_key
        self.project = project

    def write(self, results: list[EvalResult]) -> None:
        return  # no-op without api_key


class LangsmithReporter(EvalReporter):
    """Opt-in paid backend stub."""

    def __init__(self, api_key: str | None = None,
                 project: str | None = None) -> None:
        self.api_key = api_key
        self.project = project

    def write(self, results: list[EvalResult]) -> None:
        return  # no-op without api_key


# ---------------------------------------------------------------------------
# EvalRunner orchestrator
# ---------------------------------------------------------------------------
class EvalRunner:
    """Compose loader + scorer + reporter and spawn one agent per case."""

    def __init__(
        self,
        cfg: EvalConfig,
        *,
        agent_factory: Callable[[Path], Any],
        sandbox: Any | None = None,
        scorer: Scorer,
        reporter: EvalReporter,
        loader: EvalLoader | None = None,
        workspace_root: Path | str | None = None,
        fixtures_root: Path | str | None = None,
    ) -> None:
        self.cfg = cfg
        self.factory = agent_factory
        self.sandbox = sandbox
        self.scorer = scorer
        self.reporter = reporter
        self.loader = loader or EvalLoader()
        self._ws_root = Path(workspace_root) if workspace_root else None
        self._fix_root = Path(fixtures_root) if fixtures_root else None
        if self._ws_root is not None:
            self._ws_root.mkdir(parents=True, exist_ok=True)

    def run(self, suite: str | Path) -> list[EvalResult]:
        cases = self.loader.load(suite)
        results = [self._run_case(c) for c in cases]
        self.reporter.write(results)
        return results

    def regression(self, baseline: str | Path) -> dict:
        """Compare current run's pass-rate against a baseline JSONL produced
        by an earlier ``JsonlReporter.write``."""
        base_pass: dict[str, bool] = {}
        bp = Path(baseline)
        if bp.is_file():
            for line in bp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                base_pass[obj["case_id"]] = bool(obj.get("passed"))
        current = self.run(self.cfg.suite)
        regressions = [r.case_id for r in current
                       if base_pass.get(r.case_id) and not r.passed]
        improvements = [r.case_id for r in current
                        if r.passed and not base_pass.get(r.case_id, False)]
        return {
            "n":            len(current),
            "regressions":  regressions,
            "improvements": improvements,
            "pass_rate":    (sum(1 for r in current if r.passed) / len(current))
                            if current else 0.0,
        }

    # ----- internals ------------------------------------------------------
    def _run_case(self, case: EvalCase) -> EvalResult:
        repo_dir = self._stage_workspace(case)
        t0 = time.monotonic()
        output = ""
        try:
            agent = self.factory(repo_dir)
            res = agent.run(case.prompt)
            output = (getattr(res, "final", None)
                      or getattr(res, "content", None) or str(res))
        except Exception as exc:
            return EvalResult(case_id=case.id, passed=False, score=0.0,
                              duration_s=time.monotonic() - t0,
                              output=f"error: {exc}")
        duration = time.monotonic() - t0
        score, passed, notes = self.scorer.score(case, output, str(repo_dir))
        return EvalResult(case_id=case.id, passed=passed, score=score,
                          duration_s=duration, output=output,
                          judge_notes=notes)

    def _stage_workspace(self, case: EvalCase) -> Path:
        if self._ws_root is None:
            return Path(case.fixture_repo) if case.fixture_repo else Path(".")
        ws = self._ws_root / case.id
        if ws.exists():
            shutil.rmtree(ws)
        ws.mkdir(parents=True)
        if case.fixture_repo:
            src = Path(case.fixture_repo)
            if not src.is_absolute() and self._fix_root is not None:
                src = self._fix_root / case.fixture_repo
            if src.is_dir():
                shutil.copytree(src, ws, dirs_exist_ok=True)
        return ws


__all__ = [
    "EvalCase", "EvalResult", "EvalConfig",
    "EvalLoader",
    "Scorer", "FileDiffScorer", "ExitCodeScorer",
    "LlmJudgeScorer", "RecallAtKScorer",
    "EvalReporter", "JsonlReporter",
    "BraintrustReporter", "LangsmithReporter",
    "EvalRunner",
]
