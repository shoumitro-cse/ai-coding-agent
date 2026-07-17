"""telemetry/logger.py — `TelemetryLogger` orchestrator (plan section 14).

Small telemetry facade used by CLI, AgentLoop, RAG, MCP, and test-fix
flows. It preserves the legacy ``log(event, **fields)`` JSONL API while
also exposing section-14 style spans, events, metrics, sampling, and an
optional OpenTelemetry backend.

Run-time state diagram (ASCII):

    Construction path — `TelemetryLogger(path?, cfg?, clock?, collector?)`:

            TelemetryLogger(...)
                            |
                            v
            +-----------------------------+
            | cfg provided?               |
            +-------------+---------------+
                    no        | yes + path override?
                    |         v
                    |   copy cfg, but replace cfg.path
                    |   when path is provided
                    v
            TelemetryConfig(path=path or ".agent/telemetry.jsonl")
                            |
                            v
            _clock = injected clock or Clock()
            _sampler = Sampler(cfg.sample_rate)  (clamped 0.0..1.0)
                            |
                            v
            +-----------------------------+
            | collector provided?         |
            +-------------+---------------+
                    yes       | no
                    |         v
                    |   cfg.backend == "otel" ?
                    |         | yes                  | no
                    |         v                      v
                    |   OtelCollector(endpoint)  JsonlCollector(cfg.path)
                    v
            use injected collector
                            |
                            v
            _path = Path(cfg.path)   (legacy attribute)

    Legacy event path — `log(event, **fields)`:

            log(...)
                |
                v
            +-----------------------------+
            | collector is JsonlCollector?|
            +-------------+---------------+
                    yes       | no
                    |         v
                    |   now = clock.now_ns()
                    |   emit SpanRecord(name=event,
                    |                   start=end=now,
                    |                   attrs=fields)
                    v
            write_event(event, **fields)
                |
                v
            append JSONL row:
            {"ts", "event", ...fields}

    Span path — `with logger.span(name, **attrs) as bag:`:

            sampler.keep(name)?
                    | no
                    v
            yield attrs only; emit nothing

                    | yes
                    v
            start = clock.now_ns(); bag = dict(attrs)
                    |
                    v
            yield mutable bag to caller
                    |
            +---+-------------------------+
            | normal exit / exception     |
            +---+-------------------------+
                    |
                    v
            end = clock.now_ns()
            error = "TypeError: ..." only if exception happened
                    |
                    v
            collector.emit(SpanRecord(name,start,end,attrs=bag,error=error))
            exception is re-raised after recording

    Point event / metric path:

            event(name, **attrs)
                |
                +--> sampler drop? return
                |
                +--> emit 0-duration SpanRecord(name, attrs)

            metric(name, value, **labels)
                |
                v
            event("metric." + name, value=value, **labels)

Collector behavior:

    JsonlCollector(path)
        emit(span)       -> append {ts,event="span",name,duration_ms,attrs,
                                                                error?,trace_id?,span_id?,parent_id?}
        write_event(...) -> append {ts,event,...fields}
        OSError while writing is swallowed; telemetry never crashes agent

    OtelCollector(endpoint=None)
        tries to import opentelemetry.trace; if missing, _tracer=None
        emit(span) is no-op without tracer; otherwise starts an OTel span and
        writes attrs/error best-effort

Optional / default-constructed collaborators:

    TelemetryConfig defaults
        backend        str = "jsonl"          "jsonl" or "otel"
        path           str = ".agent/telemetry.jsonl"
        otel_endpoint  str|None = None
        sample_rate    float = 1.0

    TelemetryLogger constructor
        path       str|Path|None              legacy shorthand for JSONL path
        cfg        TelemetryConfig|None        default-built when omitted
        clock      Clock|None                  default Clock() uses time.time_ns
        collector  SpanCollector|None          injected collector wins over cfg

    Built internally
        _cfg        TelemetryConfig
        _clock      Clock
        _sampler    Sampler                    clamps sample_rate to [0, 1]
        _collector  JsonlCollector | OtelCollector | injected SpanCollector
        _path       Path                       legacy path attribute

Return / error contract:
        log(), event(), metric() return None and swallow collector write errors.
        span() records exceptions as span.error, then re-raises them.
"""
from __future__ import annotations

import json
import os
import random
import time
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterator


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class TelemetryConfig:
    backend:        str = "jsonl"        # "jsonl" (default) | "otel"
    path:           str = ".agent/telemetry.jsonl"
    otel_endpoint:  str | None = None
    sample_rate:    float = 1.0


@dataclass
class SpanRecord:
    name:      str
    start_ns:  int
    end_ns:    int
    attrs:     dict = field(default_factory=dict)
    parent_id: str | None = None
    trace_id:  str = ""
    span_id:   str = ""
    error:     str | None = None

    @property
    def duration_ms(self) -> float:
        return (self.end_ns - self.start_ns) / 1_000_000.0


# ---------------------------------------------------------------------------
# Clock — injectable for deterministic tests
# ---------------------------------------------------------------------------
class Clock:
    """Wraps ``time.time_ns``."""

    def now_ns(self) -> int:
        return time.time_ns()


# ---------------------------------------------------------------------------
# Sampler — head sampling
# ---------------------------------------------------------------------------
class Sampler:
    """Drop a configurable fraction of spans."""

    def __init__(self, rate: float) -> None:
        if rate < 0.0:
            rate = 0.0
        elif rate > 1.0:
            rate = 1.0
        self.rate = rate

    def keep(self, name: str) -> bool:
        if self.rate >= 1.0:
            return True
        if self.rate <= 0.0:
            return False
        return random.random() < self.rate


# ---------------------------------------------------------------------------
# SpanCollector ABC + concretes
# ---------------------------------------------------------------------------
class SpanCollector(ABC):
    @abstractmethod
    def emit(self, span: SpanRecord) -> None: ...


class JsonlCollector(SpanCollector):
    """Default — free, append-only JSONL."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def path(self) -> Path:
        return self._path

    def emit(self, span: SpanRecord) -> None:
        rec = {
            "ts": span.start_ns / 1_000_000_000,
            "event": "span",
            "name": span.name,
            "duration_ms": span.duration_ms,
            "attrs": span.attrs,
        }
        if span.error:
            rec["error"] = span.error
        if span.trace_id:
            rec["trace_id"] = span.trace_id
        if span.span_id:
            rec["span_id"] = span.span_id
        if span.parent_id:
            rec["parent_id"] = span.parent_id
        self._write(rec)

    def write_event(self, event: str, **fields) -> None:
        rec = {"ts": time.time(), "event": event, **fields}
        self._write(rec)

    def _write(self, rec: dict) -> None:
        try:
            with self._path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        except OSError:
            # Telemetry must never crash the agent.
            pass


class OtelCollector(SpanCollector):
    """OTel SDK -> OTLP endpoint. Falls back to a no-op write when the
    optional dependency is missing so the default install stays lean."""

    def __init__(self, endpoint: str | None = None) -> None:
        self.endpoint = endpoint
        self._tracer = None
        try:
            from opentelemetry import trace  # type: ignore
            self._tracer = trace.get_tracer("agent.telemetry")
        except Exception:
            self._tracer = None

    def emit(self, span: SpanRecord) -> None:
        if self._tracer is None:
            return
        try:  # pragma: no cover - exercised only when otel is installed
            with self._tracer.start_as_current_span(span.name) as s:
                for k, v in span.attrs.items():
                    s.set_attribute(k, v)
                if span.error:
                    s.set_attribute("error", span.error)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# TelemetryLogger orchestrator
# ---------------------------------------------------------------------------
class TelemetryLogger:
    """Public API.

    Two ctor forms are supported:

    * ``TelemetryLogger(path)`` — legacy; opens a JSONL collector at *path*.
    * ``TelemetryLogger(cfg=TelemetryConfig(...))`` — picks a backend.

    Both expose:

    * ``logger.log(event, **fields)`` — legacy free-form event line
    * ``logger.span(name, **attrs)`` — context manager
    * ``logger.event(name, **attrs)`` — point-in-time marker
    * ``logger.metric(name, value, **labels)`` — numeric measurement
    """

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        cfg: TelemetryConfig | None = None,
        clock: Clock | None = None,
        collector: SpanCollector | None = None,
    ) -> None:
        if cfg is None:
            cfg = TelemetryConfig(path=str(path) if path is not None
                                  else ".agent/telemetry.jsonl")
        elif path is not None:
            cfg = TelemetryConfig(
                backend=cfg.backend, path=str(path),
                otel_endpoint=cfg.otel_endpoint,
                sample_rate=cfg.sample_rate,
            )
        self._cfg = cfg
        self._clock = clock or Clock()
        self._sampler = Sampler(cfg.sample_rate)
        if collector is not None:
            self._collector: SpanCollector = collector
        elif cfg.backend == "otel":
            self._collector = OtelCollector(cfg.otel_endpoint)
        else:
            self._collector = JsonlCollector(cfg.path)
        # Legacy attribute used by some callers.
        self._path = Path(cfg.path)

    # -- legacy event API ---------------------------------------------------
    def log(self, event: str, **fields) -> None:
        col = self._collector
        if isinstance(col, JsonlCollector):
            col.write_event(event, **fields)
            return
        # Other collectors get a synthetic 0-duration span.
        now = self._clock.now_ns()
        col.emit(SpanRecord(name=event, start_ns=now, end_ns=now,
                            attrs=dict(fields)))

    # -- new section 14 surface --------------------------------------------
    @contextmanager
    def span(self, name: str, **attrs) -> Iterator[dict]:
        if not self._sampler.keep(name):
            yield dict(attrs)
            return
        start = self._clock.now_ns()
        bag: dict = dict(attrs)
        err: str | None = None
        try:
            yield bag
        except BaseException as exc:
            err = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            end = self._clock.now_ns()
            self._collector.emit(SpanRecord(
                name=name, start_ns=start, end_ns=end,
                attrs=bag, error=err,
            ))

    def event(self, name: str, **attrs) -> None:
        if not self._sampler.keep(name):
            return
        now = self._clock.now_ns()
        self._collector.emit(SpanRecord(
            name=name, start_ns=now, end_ns=now, attrs=dict(attrs),
        ))

    def metric(self, name: str, value: float, **labels) -> None:
        self.event(f"metric.{name}", value=value, **labels)

    # -- introspection ------------------------------------------------------
    @property
    def collector(self) -> SpanCollector:
        return self._collector


__all__ = [
    "TelemetryConfig", "SpanRecord",
    "Clock", "Sampler",
    "SpanCollector", "JsonlCollector", "OtelCollector",
    "TelemetryLogger",
]
