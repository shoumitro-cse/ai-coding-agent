"""Tests for plan section 16 — API errors / resilience."""
from __future__ import annotations

import time

import pytest

from agent.llm.base import LLMResponse, Message
from agent.llm.resilient import (
    BackoffPolicy,
    CircuitBreaker,
    CircuitOpen,
    FailureClassifier,
    FailureKind,
    ResilientLLM,
    RetryConfig,
    RetryRunner,
)


# ----- dataclasses --------------------------------------------------------
def test_retry_config_defaults() -> None:
    c = RetryConfig()
    assert c.max_attempts == 5 and "rate_limit" in c.retry_on


def test_failure_kind_fields() -> None:
    f = FailureKind(name="x", retryable=True)
    assert f.user_facing == ""


# ----- FailureClassifier --------------------------------------------------
class _HttpExc(Exception):
    def __init__(self, status: int, msg: str = ""):
        super().__init__(msg)
        self.status_code = status


@pytest.mark.parametrize("status,name", [
    (401, "auth"), (403, "auth"), (404, "not_found"),
    (429, "rate_limit"), (529, "rate_limit"),
    (500, "server_error"), (504, "server_error"),
    (502, "overloaded"), (503, "overloaded"),
])
def test_classifier_status_codes(status: int, name: str) -> None:
    assert FailureClassifier().classify(_HttpExc(status, "x")).name == name


def test_classifier_400_context_overflow() -> None:
    c = FailureClassifier()
    assert c.classify(_HttpExc(400, "context_length_exceeded")).name \
        == "context_overflow"
    assert c.classify(_HttpExc(400, "bad json")).name == "bad_request"


def test_classifier_timeout_and_network() -> None:
    c = FailureClassifier()
    assert c.classify(TimeoutError("oops")).name == "timeout"
    assert c.classify(ConnectionError("nope")).name == "network"


def test_classifier_unknown() -> None:
    assert FailureClassifier().classify(ValueError("???")).name == "unknown"


def test_classifier_auth_not_retryable() -> None:
    f = FailureClassifier().classify(_HttpExc(401))
    assert f.retryable is False


# ----- BackoffPolicy ------------------------------------------------------
def test_backoff_grows_exponentially_no_jitter() -> None:
    bp = BackoffPolicy(RetryConfig(initial_delay_s=1.0, multiplier=2.0,
                                   max_delay_s=100.0, jitter=False))
    assert bp.delay_for(0) == 1.0
    assert bp.delay_for(1) == 2.0
    assert bp.delay_for(2) == 4.0


def test_backoff_capped() -> None:
    bp = BackoffPolicy(RetryConfig(initial_delay_s=1.0, multiplier=10.0,
                                   max_delay_s=5.0, jitter=False))
    assert bp.delay_for(5) == 5.0


def test_backoff_jitter_within_bounds() -> None:
    bp = BackoffPolicy(RetryConfig(initial_delay_s=1.0, multiplier=2.0,
                                   max_delay_s=100.0, jitter=True))
    for _ in range(20):
        assert 0.0 <= bp.delay_for(3) <= 8.0


# ----- CircuitBreaker -----------------------------------------------------
def test_breaker_starts_closed() -> None:
    cb = CircuitBreaker(RetryConfig())
    assert cb.allow() is True and cb.state == CircuitBreaker.CLOSED


def test_breaker_opens_after_threshold() -> None:
    cb = CircuitBreaker(RetryConfig(circuit_break_after=3))
    for _ in range(3):
        cb.record_failure()
    assert cb.state == CircuitBreaker.OPEN
    assert cb.allow() is False


def test_breaker_half_open_after_reset() -> None:
    t = [0.0]
    def clk(): return t[0]
    cb = CircuitBreaker(RetryConfig(circuit_break_after=2,
                                    circuit_reset_s=10), clock=clk)
    cb.record_failure(); cb.record_failure()
    assert cb.state == CircuitBreaker.OPEN
    t[0] = 11.0
    assert cb.allow() is True and cb.state == CircuitBreaker.HALF_OPEN
    cb.record_success()
    assert cb.state == CircuitBreaker.CLOSED


def test_breaker_success_resets_counter() -> None:
    cb = CircuitBreaker(RetryConfig(circuit_break_after=3))
    cb.record_failure(); cb.record_failure()
    cb.record_success()
    cb.record_failure(); cb.record_failure()
    assert cb.state == CircuitBreaker.CLOSED


# ----- RetryRunner --------------------------------------------------------
def test_runner_returns_value_on_success() -> None:
    rr = RetryRunner(RetryConfig(), sleep=lambda _s: None)
    assert rr.call(lambda: 42) == 42


def test_runner_retries_then_succeeds() -> None:
    state = {"n": 0}
    def fn():
        state["n"] += 1
        if state["n"] < 3:
            raise _HttpExc(503, "overloaded")
        return "ok"
    rr = RetryRunner(RetryConfig(max_attempts=5,
                                 initial_delay_s=0.0,
                                 jitter=False),
                     sleep=lambda _s: None)
    assert rr.call(fn) == "ok" and state["n"] == 3


def test_runner_fail_fast_on_non_retryable() -> None:
    def fn(): raise _HttpExc(401)
    rr = RetryRunner(RetryConfig(max_attempts=5), sleep=lambda _s: None)
    with pytest.raises(_HttpExc):
        rr.call(fn)


def test_runner_raises_after_max_attempts() -> None:
    def fn(): raise _HttpExc(503)
    rr = RetryRunner(RetryConfig(max_attempts=3,
                                 initial_delay_s=0.0,
                                 jitter=False),
                     sleep=lambda _s: None)
    with pytest.raises(_HttpExc):
        rr.call(fn)


def test_runner_open_breaker_short_circuits() -> None:
    rr = RetryRunner(RetryConfig(circuit_break_after=1),
                     sleep=lambda _s: None)
    rr.breaker.record_failure()
    with pytest.raises(CircuitOpen):
        rr.call(lambda: 1)


def test_runner_emits_telemetry_event() -> None:
    seen: list = []
    class _Tel:
        def event(self, name, **kw):
            seen.append((name, kw))
    rr = RetryRunner(RetryConfig(max_attempts=3,
                                 initial_delay_s=0.0,
                                 jitter=False),
                     telemetry=_Tel(),
                     sleep=lambda _s: None)
    state = {"n": 0}
    def fn():
        state["n"] += 1
        if state["n"] < 2:
            raise _HttpExc(503)
        return 1
    rr.call(fn, op_name="x")
    assert seen and seen[0][0] == "retry.attempt"


# ----- ResilientLLM decorator ---------------------------------------------
class _StubLLM:
    def __init__(self, fail_first: int = 0):
        self.fail_first = fail_first
        self.calls = 0

    def chat(self, messages, *, tools=None, temperature=0.2, max_tokens=1024):
        self.calls += 1
        if self.calls <= self.fail_first:
            raise _HttpExc(503)
        return LLMResponse(content="ok")


def test_resilient_legacy_ctor_still_works() -> None:
    rl = ResilientLLM(_StubLLM(), max_retries=2, base_delay=0.0)
    assert rl._cfg.max_attempts == 3 and rl._cfg.initial_delay_s == 0.0


def test_resilient_chat_retries_until_success() -> None:
    inner = _StubLLM(fail_first=2)
    rl = ResilientLLM(inner, cfg=RetryConfig(max_attempts=5,
                                             initial_delay_s=0.0,
                                             jitter=False))
    assert rl.chat([Message(role="user", content="hi")]).content == "ok"
    assert inner.calls == 3


def test_resilient_chat_fail_fast_on_auth() -> None:
    class _Auth(_StubLLM):
        def chat(self, messages, **kw):
            raise _HttpExc(401)
    rl = ResilientLLM(_Auth(), cfg=RetryConfig(max_attempts=5,
                                               initial_delay_s=0.0))
    with pytest.raises(_HttpExc):
        rl.chat([Message(role="user", content="hi")])
