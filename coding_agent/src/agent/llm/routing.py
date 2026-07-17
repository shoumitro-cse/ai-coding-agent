"""llm/routing.py — `ModelRouter` (plan section 17).

Five cooperating classes behind a single ``ModelRouter(LLMClient)``:

* :class:`RoutingPolicy`, :class:`RoutingDecision` — dataclasses
* :class:`Classifier` — cheap/strong heuristic from message context
* :class:`CostMeter` — tokens × price-list -> USD
* :class:`BudgetGuard` — per-session / per-day spend caps
* :class:`RoutingTelemetry` — record decisions through :class:`TelemetryLogger`
* :class:`ModelRouter(LLMClient)` — orchestrator

Back-compat:
* ``ModelRouter(free, paid, prefer="auto", escalate_chars=4000)`` — legacy form
* ``ModelRouter(cheap=..., strong=..., policy=..., budget=..., telemetry=...)``
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agent.llm.base import LLMClient, LLMResponse


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class RoutingPolicy:
    cheap_max_tokens:     int   = 2_000
    strong_keywords:      list[str] = field(default_factory=lambda: [
        "plan", "refactor", "design", "architect", "debug", "patch"])
    multi_file_threshold: int   = 3
    cost_ceiling_usd:     float = 0.10
    explain:              bool  = True


@dataclass
class RoutingDecision:
    backend: str    # "cheap" | "strong"
    reason:  str = ""


# ---------------------------------------------------------------------------
# Classifier — cheap signals only
# ---------------------------------------------------------------------------
class Classifier:
    """Decide cheap-vs-strong from cheap signals (no extra LLM call)."""

    def __init__(self, policy: RoutingPolicy) -> None:
        self.policy = policy

    def decide(self, messages: list, context: dict | None = None
               ) -> RoutingDecision:
        ctx = context or {}
        # Mid-loop tool reasoning -> stronger model helps.
        for m in messages:
            tcs = getattr(m, "tool_calls", None)
            if tcs:
                return RoutingDecision("strong", "tool_calls in history")
        total_chars = sum(len(self._content(m)) for m in messages)
        if total_chars >= self.policy.cheap_max_tokens * 4:
            return RoutingDecision("strong",
                                   f"prompt size {total_chars}c exceeds threshold")
        if int(ctx.get("files_touched", 0) or 0) > self.policy.multi_file_threshold:
            return RoutingDecision("strong", "multi-file edit")
        joined = " ".join(self._content(m) for m in messages).lower()
        for kw in self.policy.strong_keywords:
            if kw and kw in joined:
                return RoutingDecision("strong", f"keyword '{kw}'")
        return RoutingDecision("cheap", "default")

    @staticmethod
    def _content(m) -> str:
        if isinstance(m, dict):
            return str(m.get("content") or "")
        return str(getattr(m, "content", "") or "")


# ---------------------------------------------------------------------------
# CostMeter — tokens × price-list -> USD
# ---------------------------------------------------------------------------
class CostMeter:
    """Estimate dollars for a call from a static price-list.

    ``prices`` shape: ``{"model_name": {"in": 3.0, "out": 15.0}}`` (USD per 1M tokens).
    Free / unknown models report 0.0 so the meter is always safe to call.
    """

    def __init__(self, prices: dict[str, dict] | None = None) -> None:
        self.prices = prices or {}

    def estimate(self, model: str, in_tokens: int, out_tokens: int) -> float:
        p = self.prices.get(model) or {}
        pin = float(p.get("in", 0.0))
        pout = float(p.get("out", 0.0))
        return (in_tokens * pin + out_tokens * pout) / 1_000_000.0


# ---------------------------------------------------------------------------
# BudgetGuard — per-session / per-day spend caps
# ---------------------------------------------------------------------------
class BudgetGuard:
    """Force the cheap path once a daily / session ceiling is hit."""

    def __init__(self, daily_usd: float, session_usd: float) -> None:
        self.daily_usd = float(daily_usd)
        self.session_usd = float(session_usd)
        self._spend_session = 0.0
        self._spend_daily = 0.0

    @property
    def spend_session(self) -> float:
        return self._spend_session

    @property
    def spend_daily(self) -> float:
        return self._spend_daily

    def allow_strong(self) -> bool:
        return (self._spend_session < self.session_usd
                and self._spend_daily < self.daily_usd)

    def note_spend(self, usd: float) -> None:
        self._spend_session += float(usd)
        self._spend_daily += float(usd)


# ---------------------------------------------------------------------------
# RoutingTelemetry — record per-call decision
# ---------------------------------------------------------------------------
class RoutingTelemetry:
    """Adapter onto a TelemetryLogger-shaped object."""

    def __init__(self, telemetry: Any) -> None:
        self.tel = telemetry

    def record(self, dec: RoutingDecision, model: str, cost: float) -> None:
        if self.tel is None:
            return
        try:
            self.tel.event(
                "router.decision",
                backend=dec.backend, reason=dec.reason,
                model=model, cost_usd=cost,
            )
        except Exception:
            pass  # never crash on telemetry


# ---------------------------------------------------------------------------
# ModelRouter — orchestrator
# ---------------------------------------------------------------------------
class ModelRouter(LLMClient):
    """Pick the ``cheap`` or ``strong`` inner :class:`LLMClient` per call.

    The legacy ``ModelRouter(free, paid, prefer=..., escalate_chars=...)``
    form is preserved verbatim. The new ``ModelRouter(cheap=..., strong=...,
    policy=..., budget=..., telemetry=...)`` form opts into the §17 stack.
    """

    def __init__(
        self,
        free: LLMClient | None = None,
        paid: LLMClient | None = None,
        prefer: str = "auto",
        escalate_chars: int = 4_000,
        *,
        cheap: LLMClient | None = None,
        strong: LLMClient | None = None,
        policy: RoutingPolicy | None = None,
        budget: BudgetGuard | None = None,
        telemetry: Any | None = None,
        cost_meter: CostMeter | None = None,
    ) -> None:
        self._cheap = cheap or free
        self._strong = strong or paid
        if self._cheap is None:
            raise TypeError("ModelRouter requires at least a cheap/free client")
        self._prefer = prefer  # legacy: "free" | "paid" | "auto"
        self._thresh = int(escalate_chars)
        self._policy = policy or RoutingPolicy(cheap_max_tokens=max(
            500, escalate_chars // 4))
        self._classifier = Classifier(self._policy)
        self._budget = budget
        self._tel: RoutingTelemetry | None = (
            telemetry if isinstance(telemetry, RoutingTelemetry)
            else (RoutingTelemetry(telemetry) if telemetry is not None else None)
        )
        self._cost = cost_meter or CostMeter()

    # -- public properties (introspection) ---------------------------------
    @property
    def cheap(self) -> LLMClient:
        return self._cheap  # type: ignore[return-value]

    @property
    def strong(self) -> LLMClient | None:
        return self._strong

    # -- ABC ---------------------------------------------------------------
    def chat(self, messages, *, tools=None, temperature=0.2,
             max_tokens=1024) -> LLMResponse:
        dec = self._decide(messages)
        if dec.backend == "strong" and self._strong is None:
            dec = RoutingDecision("cheap", "no strong backend configured")
        if dec.backend == "strong" and self._budget and not self._budget.allow_strong():
            dec = RoutingDecision("cheap", "budget cap reached")
        client = self._strong if dec.backend == "strong" else self._cheap
        assert client is not None
        resp = client.chat(messages, tools=tools,
                           temperature=temperature, max_tokens=max_tokens)
        usage = resp.usage or {}
        cost = self._cost.estimate(
            resp.model or getattr(client, "model", ""),
            int(usage.get("prompt_tokens", 0)),
            int(usage.get("completion_tokens", 0)),
        )
        if self._budget and dec.backend == "strong":
            self._budget.note_spend(cost)
        if self._tel is not None:
            self._tel.record(dec, resp.model
                             or getattr(client, "model", "?"), cost)
        return resp

    # -- internals ---------------------------------------------------------
    def _decide(self, messages) -> RoutingDecision:
        # Legacy preferences win when explicitly chosen.
        if self._prefer == "free":
            return RoutingDecision("cheap", "prefer=free")
        if self._prefer == "paid":
            return RoutingDecision("strong", "prefer=paid")
        # "auto": legacy escalate_chars threshold first (size-based),
        # then fall back to the §17 Classifier for keywords / tool history.
        msgs = list(messages)
        for m in msgs:
            if getattr(m, "tool_calls", None):
                return RoutingDecision("strong", "tool_calls in history")
        total_chars = sum(len(self._content(m)) for m in msgs)
        if total_chars >= self._thresh:
            return RoutingDecision("strong",
                                   f"prompt size {total_chars}c >= {self._thresh}")
        return self._classifier.decide(msgs, context={})

    @staticmethod
    def _content(m) -> str:
        if isinstance(m, dict):
            return str(m.get("content") or "")
        return str(getattr(m, "content", "") or "")


__all__ = [
    "RoutingPolicy", "RoutingDecision",
    "Classifier", "CostMeter", "BudgetGuard", "RoutingTelemetry",
    "ModelRouter",
]
