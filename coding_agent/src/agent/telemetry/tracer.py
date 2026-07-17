"""telemetry/tracer.py — `TracingLLM` decorator."""
from __future__ import annotations

import time

from agent.llm.base import LLMClient, LLMResponse
from agent.telemetry.cost import CostCalculator
from agent.telemetry.logger import TelemetryLogger


class TracingLLM(LLMClient):
    def __init__(self, inner: LLMClient, logger: TelemetryLogger,
                 cost: CostCalculator | None = None) -> None:
        self._inner = inner; self._log = logger; self._cost = cost

    def chat(self, messages, *, tools=None, temperature=0.2, max_tokens=1024) -> LLMResponse:
        t0 = time.time()
        resp = self._inner.chat(messages, tools=tools, temperature=temperature, max_tokens=max_tokens)
        usage = resp.usage or {}
        in_t  = int(usage.get("prompt_tokens",     0))
        out_t = int(usage.get("completion_tokens", 0))
        cost = self._cost.cost(resp.model, in_t, out_t) if self._cost else 0.0
        self._log.log("llm.chat",
            model=resp.model, in_tokens=in_t, out_tokens=out_t,
            tool_calls=len(resp.tool_calls), latency_ms=int((time.time() - t0) * 1000),
            cost_usd=cost,
        )
        return resp
