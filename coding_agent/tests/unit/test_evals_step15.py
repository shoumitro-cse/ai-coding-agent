"""Tests for plan section 15 — eval harness (evals/harness.py)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

# evals/ is at the repo root; tests already include it via conftest sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evals.harness import (
    BraintrustReporter,
    EvalCase,
    EvalConfig,
    EvalLoader,
    EvalReporter,
    EvalResult,
    EvalRunner,
    ExitCodeScorer,
    FileDiffScorer,
    JsonlReporter,
    LangsmithReporter,
    LlmJudgeScorer,
    RecallAtKScorer,
    Scorer,
)


# ----- dataclasses --------------------------------------------------------
def test_eval_case_minimum() -> None:
    c = EvalCase(id="x", prompt="p")
    assert c.gold_paths == [] and c.test_cmd is None


def test_eval_config_defaults() -> None:
    c = EvalConfig(suite="s")
    assert c.scorer == "file_diff" and c.parallel == 1


def test_eval_result_fields() -> None:
    r = EvalResult(case_id="x", passed=True, score=1.0, duration_s=0.5)
    assert r.output == "" and r.judge_notes == ""


# ----- EvalLoader ---------------------------------------------------------
def test_loader_parses_jsonl(tmp_path: Path) -> None:
    p = tmp_path / "s.jsonl"
    p.write_text(
        '{"id":"a","prompt":"hi"}\n'
        '\n'
        '# comment\n'
        '{"id":"b","prompt":"hi","gold_paths":["x"],"test_cmd":["true"]}\n'
    )
    cases = EvalLoader().load(p)
    assert [c.id for c in cases] == ["a", "b"]
    assert cases[1].test_cmd == ["true"]


def test_loader_missing_file_returns_empty(tmp_path: Path) -> None:
    assert EvalLoader().load(tmp_path / "nope.jsonl") == []


def test_loader_skips_bad_lines(tmp_path: Path) -> None:
    p = tmp_path / "s.jsonl"
    p.write_text("not json\n{\"id\":\"x\",\"prompt\":\"p\"}\n")
    cases = EvalLoader().load(p)
    assert [c.id for c in cases] == ["x"]


# ----- Scorer ABC + concretes ---------------------------------------------
def test_scorer_is_abstract() -> None:
    with pytest.raises(TypeError):
        Scorer()  # type: ignore[abstract]


def test_file_diff_scorer_no_expectation_passes() -> None:
    s, p, _ = FileDiffScorer().score(
        EvalCase(id="x", prompt="p"), "", ".",
    )
    assert p is True and s == 1.0


def test_exit_code_scorer_passes_on_zero(tmp_path: Path) -> None:
    case = EvalCase(id="x", prompt="p", test_cmd=["true"])
    s, p, _ = ExitCodeScorer().score(case, "", str(tmp_path))
    assert p is True and s == 1.0


def test_exit_code_scorer_fails_on_nonzero(tmp_path: Path) -> None:
    case = EvalCase(id="x", prompt="p", test_cmd=["false"])
    s, p, _ = ExitCodeScorer().score(case, "", str(tmp_path))
    assert p is False and s == 0.0


def test_exit_code_scorer_no_cmd() -> None:
    s, p, notes = ExitCodeScorer().score(EvalCase(id="x", prompt="p"), "", ".")
    assert p is False and "no test_cmd" in notes


def test_llm_judge_pass() -> None:
    class _LLM:
        def chat(self, messages, **kw):
            from agent.llm.base import LLMResponse
            return LLMResponse(content="PASS\nlooks correct")
    s, p, notes = LlmJudgeScorer(_LLM()).score(
        EvalCase(id="x", prompt="p", rubric="ok?"), "out", ".",
    )
    assert p is True and s == 1.0 and "PASS" in notes


def test_llm_judge_fail() -> None:
    class _LLM:
        def chat(self, messages, **kw):
            from agent.llm.base import LLMResponse
            return LLMResponse(content="FAIL\nbroken")
    s, p, _ = LlmJudgeScorer(_LLM()).score(
        EvalCase(id="x", prompt="p"), "out", ".",
    )
    assert p is False and s == 0.0


def test_llm_judge_swallows_errors() -> None:
    class _LLM:
        def chat(self, messages, **kw):
            raise RuntimeError("boom")
    s, p, notes = LlmJudgeScorer(_LLM()).score(
        EvalCase(id="x", prompt="p"), "out", ".",
    )
    assert p is False and "judge_error" in notes


def test_recall_at_k_full_recall() -> None:
    class _Ret:
        def search(self, q, k):
            return [{"path": "a"}, {"path": "b"}]
    s, p, notes = RecallAtKScorer(_Ret()).score(
        EvalCase(id="x", prompt="p", gold_paths=["a", "b"]), "", ".",
    )
    assert s == 1.0 and p is True and "recall@10=1.00" in notes


def test_recall_at_k_partial() -> None:
    class _Ret:
        def search(self, q, k):
            return [{"path": "a"}]
    s, p, _ = RecallAtKScorer(_Ret()).score(
        EvalCase(id="x", prompt="p", gold_paths=["a", "b"]), "", ".",
    )
    assert s == 0.5 and p is False


def test_recall_at_k_no_gold_passes() -> None:
    class _Ret:
        def search(self, q, k): return []
    s, p, _ = RecallAtKScorer(_Ret()).score(
        EvalCase(id="x", prompt="p"), "", ".",
    )
    assert s == 1.0 and p is True


# ----- EvalReporter ABC + concretes ---------------------------------------
def test_eval_reporter_is_abstract() -> None:
    with pytest.raises(TypeError):
        EvalReporter()  # type: ignore[abstract]


def test_jsonl_reporter_directory_path(tmp_path: Path) -> None:
    rep = JsonlReporter(tmp_path / "out")
    rep.write([EvalResult(case_id="x", passed=True, score=1.0, duration_s=0.1)])
    rec = json.loads((tmp_path / "out" / "results.jsonl").read_text().strip())
    assert rec["case_id"] == "x" and rec["passed"] is True


def test_jsonl_reporter_explicit_file(tmp_path: Path) -> None:
    p = tmp_path / "r.jsonl"
    JsonlReporter(p).write([
        EvalResult(case_id="a", passed=False, score=0.0, duration_s=0.0)])
    assert "a" in p.read_text()


def test_braintrust_and_langsmith_are_no_ops() -> None:
    BraintrustReporter().write([])
    LangsmithReporter().write([])


# ----- EvalRunner ---------------------------------------------------------
class _StubAgent:
    def __init__(self, repo: Path):
        self.repo = repo

    def run(self, prompt: str):
        class _R:
            final = "agent says ok"
        return _R()


def test_runner_run_pipes_through_scorer_and_reporter(tmp_path: Path) -> None:
    suite = tmp_path / "s.jsonl"
    suite.write_text('{"id":"a","prompt":"do","test_cmd":["true"]}\n')
    out = tmp_path / "out"
    runner = EvalRunner(
        EvalConfig(suite=str(suite), scorer="exit_code"),
        agent_factory=_StubAgent,
        scorer=ExitCodeScorer(),
        reporter=JsonlReporter(out),
        workspace_root=tmp_path / "ws",
    )
    results = runner.run(suite)
    assert len(results) == 1 and results[0].passed is True
    rec = json.loads((out / "results.jsonl").read_text().strip())
    assert rec["case_id"] == "a"


def test_runner_swallows_agent_errors(tmp_path: Path) -> None:
    class _BadAgent(_StubAgent):
        def run(self, prompt: str):
            raise RuntimeError("kaboom")
    suite = tmp_path / "s.jsonl"
    suite.write_text('{"id":"a","prompt":"x"}\n')
    runner = EvalRunner(
        EvalConfig(suite=str(suite)),
        agent_factory=_BadAgent,
        scorer=ExitCodeScorer(),
        reporter=JsonlReporter(tmp_path / "out"),
        workspace_root=tmp_path / "ws",
    )
    results = runner.run(suite)
    assert results[0].passed is False
    assert "kaboom" in results[0].output


def test_runner_regression_detects_drop(tmp_path: Path) -> None:
    suite = tmp_path / "s.jsonl"
    suite.write_text('{"id":"a","prompt":"p","test_cmd":["false"]}\n')
    baseline = tmp_path / "base.jsonl"
    baseline.write_text(json.dumps(
        {"case_id": "a", "passed": True, "score": 1.0,
         "duration_s": 0.0, "judge_notes": ""}) + "\n")
    runner = EvalRunner(
        EvalConfig(suite=str(suite), scorer="exit_code"),
        agent_factory=_StubAgent,
        scorer=ExitCodeScorer(),
        reporter=JsonlReporter(tmp_path / "out"),
        workspace_root=tmp_path / "ws",
    )
    rep = runner.regression(baseline)
    assert rep["regressions"] == ["a"]


def test_runner_stages_fixture_repo(tmp_path: Path) -> None:
    fix = tmp_path / "fix" / "repo1"
    fix.mkdir(parents=True)
    (fix / "hello.txt").write_text("hi")
    suite = tmp_path / "s.jsonl"
    suite.write_text('{"id":"a","prompt":"p","fixture_repo":"repo1"}\n')
    runner = EvalRunner(
        EvalConfig(suite=str(suite)),
        agent_factory=_StubAgent,
        scorer=FileDiffScorer(),
        reporter=JsonlReporter(tmp_path / "out"),
        workspace_root=tmp_path / "ws",
        fixtures_root=tmp_path / "fix",
    )
    runner.run(suite)
    assert (tmp_path / "ws" / "a" / "hello.txt").read_text() == "hi"
