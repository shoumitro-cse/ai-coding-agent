"""Tests for plan section 14 — telemetry."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.llm.base import LLMResponse, Message
from agent.telemetry.logger import (
    Clock,
    JsonlCollector,
    OtelCollector,
    Sampler,
    SpanCollector,
    SpanRecord,
    TelemetryConfig,
    TelemetryLogger,
)
from agent.telemetry.tracer import TracingLLM


# ----- dataclasses --------------------------------------------------------
def test_telemetry_config_defaults() -> None:
    c = TelemetryConfig()
    assert c.backend == "jsonl" and c.sample_rate == 1.0


def test_span_record_duration_ms() -> None:
    s = SpanRecord(name="x", start_ns=0, end_ns=2_500_000)
    assert s.duration_ms == pytest.approx(2.5)


# ----- Clock --------------------------------------------------------------
def test_clock_returns_int_ns() -> None:
    n = Clock().now_ns()
    assert isinstance(n, int) and n > 0


# ----- Sampler ------------------------------------------------------------
def test_sampler_full_keeps_everything() -> None:
    s = Sampler(1.0)
    assert all(s.keep(f"x{i}") for i in range(20))


def test_sampler_zero_drops_everything() -> None:
    s = Sampler(0.0)
    assert not any(s.keep(f"x{i}") for i in range(20))


def test_sampler_clamps_out_of_range() -> None:
    assert Sampler(-1.0).rate == 0.0 and Sampler(2.0).rate == 1.0


# ----- SpanCollector ABC --------------------------------------------------
def test_span_collector_is_abstract() -> None:
    with pytest.raises(TypeError):
        SpanCollector()  # type: ignore[abstract]


# ----- JsonlCollector -----------------------------------------------------
def test_jsonl_collector_writes_span(tmp_path: Path) -> None:
    p = tmp_path / "t.jsonl"
    c = JsonlCollector(p)
    c.emit(SpanRecord(name="rag.search", start_ns=0, end_ns=1_000_000,
                      attrs={"lang": "py"}))
    rec = json.loads(p.read_text().strip())
    assert rec["event"] == "span" and rec["name"] == "rag.search"
    assert rec["duration_ms"] == pytest.approx(1.0)
    assert rec["attrs"]["lang"] == "py"


def test_jsonl_collector_writes_event(tmp_path: Path) -> None:
    p = tmp_path / "t.jsonl"
    JsonlCollector(p).write_event("agent.start", task="hi")
    rec = json.loads(p.read_text().strip())
    assert rec["event"] == "agent.start" and rec["task"] == "hi"


def test_jsonl_collector_swallows_oserror(tmp_path: Path) -> None:
    c = JsonlCollector(tmp_path / "t.jsonl")
    c._path = Path("/nonexistent/path/that/does/not/exist/x.jsonl")
    # Should not raise.
    c.emit(SpanRecord(name="x", start_ns=0, end_ns=0))


# ----- OtelCollector ------------------------------------------------------
def test_otel_collector_no_op_when_missing() -> None:
    c = OtelCollector()
    c._tracer = None  # force missing-dep branch
    c.emit(SpanRecord(name="x", start_ns=0, end_ns=0))


# ----- TelemetryLogger ----------------------------------------------------
def test_logger_legacy_path_ctor_writes_log(tmp_path: Path) -> None:
    p = tmp_path / "t.jsonl"
    log = TelemetryLogger(p)
    log.log("agent.start", task="hi")
    rec = json.loads(p.read_text().strip())
    assert rec["event"] == "agent.start" and rec["task"] == "hi"


def test_logger_cfg_ctor(tmp_path: Path) -> None:
    p = tmp_path / "t.jsonl"
    log = TelemetryLogger(cfg=TelemetryConfig(path=str(p)))
    assert isinstance(log.collector, JsonlCollector)
    log.log("agent.start")
    assert p.exists()


def test_logger_span_writes_duration(tmp_path: Path) -> None:
    p = tmp_path / "t.jsonl"
    log = TelemetryLogger(p)
    with log.span("rag.search", lang="py"):
        pass
    rec = json.loads(p.read_text().strip())
    assert rec["event"] == "span" and rec["name"] == "rag.search"
    assert "duration_ms" in rec and rec["attrs"]["lang"] == "py"


def test_logger_span_records_error(tmp_path: Path) -> None:
    p = tmp_path / "t.jsonl"
    log = TelemetryLogger(p)
    with pytest.raises(ValueError):
        with log.span("boom"):
            raise ValueError("nope")
    rec = json.loads(p.read_text().strip())
    assert rec["error"].startswith("ValueError")


def test_logger_span_attrs_mutable_in_block(tmp_path: Path) -> None:
    p = tmp_path / "t.jsonl"
    log = TelemetryLogger(p)
    with log.span("x") as s:
        s["added"] = 7
    rec = json.loads(p.read_text().strip())
    assert rec["attrs"]["added"] == 7


def test_logger_event_emits_zero_duration_span(tmp_path: Path) -> None:
    p = tmp_path / "t.jsonl"
    log = TelemetryLogger(p)
    log.event("ping", who="me")
    rec = json.loads(p.read_text().strip())
    assert rec["name"] == "ping" and rec["duration_ms"] == 0.0
    assert rec["attrs"]["who"] == "me"


def test_logger_metric_uses_metric_prefix(tmp_path: Path) -> None:
    p = tmp_path / "t.jsonl"
    log = TelemetryLogger(p)
    log.metric("rag.hits", 12.0, lang="py")
    rec = json.loads(p.read_text().strip())
    assert rec["name"] == "metric.rag.hits"
    assert rec["attrs"]["value"] == 12.0


def test_logger_sampler_drops_span_when_rate_zero(tmp_path: Path) -> None:
    p = tmp_path / "t.jsonl"
    log = TelemetryLogger(cfg=TelemetryConfig(path=str(p), sample_rate=0.0))
    with log.span("x"):
        pass
    log.event("y")
    assert not p.exists() or p.read_text() == ""


def test_logger_injectable_clock(tmp_path: Path) -> None:
    class _Clk(Clock):
        def now_ns(self) -> int:
            return 42
    p = tmp_path / "t.jsonl"
    log = TelemetryLogger(p, clock=_Clk())
    log.event("hello")
    rec = json.loads(p.read_text().strip())
    assert rec["ts"] == 42 / 1_000_000_000


# ----- TracingLLM (still works with new logger) ---------------------------
class _StubLLM:
    def chat(self, messages, *, tools=None, temperature=0.2, max_tokens=1024):
        return LLMResponse(content="ok", model="m",
                           usage={"prompt_tokens": 10, "completion_tokens": 5})


def test_tracing_llm_logs_chat(tmp_path: Path) -> None:
    p = tmp_path / "t.jsonl"
    tl = TracingLLM(_StubLLM(), TelemetryLogger(p))
    tl.chat([Message(role="user", content="hi")])
    rec = json.loads(p.read_text().strip())
    assert rec["event"] == "llm.chat" and rec["in_tokens"] == 10
