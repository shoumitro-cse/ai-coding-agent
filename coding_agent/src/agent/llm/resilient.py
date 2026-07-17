"""llm/resilient.py — `ResilientLLM` + retry harness (plan section 16).

Five cooperating classes behind a single ``ResilientLLM(inner)`` decorator:

* :class:`RetryConfig`, :class:`FailureKind` — dataclasses
* :class:`FailureClassifier` — provider exception -> :class:`FailureKind`
* :class:`BackoffPolicy` — exponential delay with jitter
* :class:`CircuitBreaker` — closed / open / half-open
* :class:`RetryRunner` — generic retry harness (reusable)
* :class:`ResilientLLM(LLMClient)` — outermost LLM decorator

Back-compat: legacy ``ResilientLLM(inner, max_retries=N, base_delay=B)`` keeps
working — those positional/keyword args are translated into a :class:`RetryConfig`
internally.
"""
from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable, TypeVar

from agent.llm.base import LLMClient, LLMResponse

log = logging.getLogger(__name__)

T = TypeVar("T")


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class RetryConfig:
    max_attempts:        int   = 5
    initial_delay_s:     float = 0.5
    max_delay_s:         float = 30.0
    multiplier:          float = 2.0
    jitter:              bool  = True
    retry_on:            list[str] = field(default_factory=lambda: [
        "rate_limit", "overloaded", "network", "timeout", "server_error",
    ])
    circuit_break_after: int = 8
    circuit_reset_s:     int = 60


@dataclass
class FailureKind:
    name:        str
    retryable:   bool
    user_facing: str = ""


# ---------------------------------------------------------------------------
# Classifier — exception -> FailureKind
# ---------------------------------------------------------------------------
class FailureClassifier:
    """Map provider exceptions to a small taxonomy of :class:`FailureKind`s."""

    AUTH = FailureKind("auth", False, "authentication failed")
    NOT_FOUND = FailureKind("not_found", False, "resource not found")
    BAD_REQUEST = FailureKind("bad_request", False, "invalid request")
    CONTEXT_OVERFLOW = FailureKind("context_overflow", False,
                                   "prompt exceeded the model's context window")
    RATE_LIMIT = FailureKind("rate_limit", True, "rate limited; retrying")
    OVERLOADED = FailureKind("overloaded", True, "provider overloaded; retrying")
    SERVER_ERROR = FailureKind("server_error", True, "server error; retrying")
    NETWORK = FailureKind("network", True, "network error; retrying")
    TIMEOUT = FailureKind("timeout", True, "timeout; retrying")
    UNKNOWN = FailureKind("unknown", False, "unrecognised error")

    def classify(self, exc: BaseException) -> FailureKind:
        status = (getattr(exc, "status_code", None)
                  or getattr(exc, "status", None))
        # Some clients nest the response on the exception.
        if status is None:
            resp = getattr(exc, "response", None)
            status = getattr(resp, "status_code", None) if resp else None
        msg = str(exc).lower()
        if status in (401, 403):
            return self.AUTH
        if status == 404:
            return self.NOT_FOUND
        if status == 400:
            if "context" in msg or "max_tokens" in msg or "context_length" in msg:
                return self.CONTEXT_OVERFLOW
            return self.BAD_REQUEST
        if status in (429, 529):
            return self.RATE_LIMIT
        if status in (502, 503):
            return self.OVERLOADED
        if status in (500, 504):
            return self.SERVER_ERROR
        if isinstance(exc, TimeoutError) or "timeout" in msg or "timed out" in msg:
            return self.TIMEOUT
        if isinstance(exc, (ConnectionError, OSError)) or "connection" in msg:
            return self.NETWORK
        return self.UNKNOWN


# ---------------------------------------------------------------------------
# Backoff
# ---------------------------------------------------------------------------
class BackoffPolicy:
    """Exponential backoff with full jitter (AWS recipe), capped at max_delay_s."""

    def __init__(self, cfg: RetryConfig) -> None:
        self.cfg = cfg

    def delay_for(self, attempt: int) -> float:
        cfg = self.cfg
        raw = cfg.initial_delay_s * (cfg.multiplier ** max(0, attempt))
        cap = min(cfg.max_delay_s, raw)
        if cfg.jitter:
            return random.uniform(0.0, cap)
        return cap


# ---------------------------------------------------------------------------
# Circuit breaker
# ---------------------------------------------------------------------------
class CircuitOpen(RuntimeError):
    """Raised when the breaker is open and short-circuits a call."""


class CircuitBreaker:
    """Three-state breaker: closed -> open -> half-open."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"

    def __init__(self, cfg: RetryConfig, *, clock=time.monotonic) -> None:
        self.cfg = cfg
        self._clock = clock
        self._state = self.CLOSED
        self._consec_failures = 0
        self._opened_at: float | None = None

    @property
    def state(self) -> str:
        return self._state

    def record_success(self) -> None:
        self._consec_failures = 0
        self._state = self.CLOSED
        self._opened_at = None

    def record_failure(self) -> None:
        self._consec_failures += 1
        if self._consec_failures >= self.cfg.circuit_break_after:
            self._state = self.OPEN
            self._opened_at = self._clock()

    def allow(self) -> bool:
        if self._state == self.CLOSED:
            return True
        if self._state == self.OPEN:
            assert self._opened_at is not None
            if (self._clock() - self._opened_at) >= self.cfg.circuit_reset_s:
                self._state = self.HALF_OPEN
                return True
            return False
        return True  # half_open: let one probe through


# ---------------------------------------------------------------------------
# Retry harness
# ---------------------------------------------------------------------------
class RetryRunner:
    """Generic retry harness; reused by :class:`ResilientLLM` and any other
    client that needs the same policy."""

    def __init__(
        self,
        cfg: RetryConfig,
        *,
        classifier: FailureClassifier | None = None,
        backoff: BackoffPolicy | None = None,
        breaker: CircuitBreaker | None = None,
        telemetry: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.cfg = cfg
        self.classifier = classifier or FailureClassifier()
        self.backoff = backoff or BackoffPolicy(cfg)
        self.breaker = breaker or CircuitBreaker(cfg)
        self.telemetry = telemetry
        self._sleep = sleep

    def call(self, fn: Callable[[], T], *, op_name: str = "") -> T:
        if not self.breaker.allow():
            raise CircuitOpen(f"circuit open for {op_name or 'op'}")
        last: BaseException | None = None
        for attempt in range(self.cfg.max_attempts):
            try:
                result = fn()
            except BaseException as exc:
                last = exc
                kind = self.classifier.classify(exc)
                if not kind.retryable:
                    self.breaker.record_failure()
                    if self.telemetry is not None:
                        self._emit(op_name, attempt, kind, retried=False)
                    raise
                if attempt == self.cfg.max_attempts - 1:
                    self.breaker.record_failure()
                    if self.telemetry is not None:
                        self._emit(op_name, attempt, kind, retried=False)
                    raise
                delay = self.backoff.delay_for(attempt)
                if self.telemetry is not None:
                    self._emit(op_name, attempt, kind, retried=True, delay_s=delay)
                log.warning("%s %s; retry in %.2fs (attempt %d/%d)",
                            op_name or "call", kind.name, delay,
                            attempt + 1, self.cfg.max_attempts)
                self._sleep(delay)
                continue
            self.breaker.record_success()
            return result
        # unreachable
        raise RuntimeError("retry loop exhausted") from last

    def _emit(self, op_name: str, attempt: int, kind: FailureKind,
              *, retried: bool, delay_s: float = 0.0) -> None:
        try:
            self.telemetry.event(
                "retry.attempt", op=op_name, attempt=attempt,
                kind=kind.name, retried=retried, delay_s=delay_s,
            )
        except Exception:  # never crash on telemetry failure
            pass


# ---------------------------------------------------------------------------
# ResilientLLM decorator
# ---------------------------------------------------------------------------
class ResilientLLM(LLMClient):
    """Outermost decorator: retries every wrapped layer as one operation.

    Polymorphic ctor:
    * ``ResilientLLM(inner)`` — defaults
    * ``ResilientLLM(inner, max_retries=N, base_delay=B)`` — legacy form
    * ``ResilientLLM(inner, cfg=RetryConfig(...), telemetry=tel)`` — new form
    """

    def __init__(
        self,
        inner: LLMClient,
        max_retries: int | None = None,
        base_delay: float | None = None,
        *,
        cfg: RetryConfig | None = None,
        telemetry: Any | None = None,
        runner: RetryRunner | None = None,
    ) -> None:
        if cfg is None:
            cfg = RetryConfig()
            if max_retries is not None:
                cfg.max_attempts = int(max_retries) + 1
            if base_delay is not None:
                cfg.initial_delay_s = float(base_delay)
        self._inner = inner
        self._cfg = cfg
        self._runner = runner or RetryRunner(cfg, telemetry=telemetry)

    def chat(self, messages, *, tools=None, temperature=0.2,
             max_tokens=1024) -> LLMResponse:
        return self._runner.call(
            lambda: self._inner.chat(messages, tools=tools,
                                     temperature=temperature,
                                     max_tokens=max_tokens),
            op_name="llm.chat",
        )


__all__ = [
    "RetryConfig", "FailureKind",
    "FailureClassifier",
    "BackoffPolicy",
    "CircuitBreaker", "CircuitOpen",
    "RetryRunner",
    "ResilientLLM",
]
