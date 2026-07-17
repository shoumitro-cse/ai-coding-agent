"""core/budget.py — `ContextBudget` orchestrator (plan §10).

Two construction modes:

* Legacy (used by ``cli.py``, ``AgentLoop``, several tests):
    ``ContextBudget(max_tokens=16_000, reserve=2_000)`` — exposes
    :py:meth:`pack(system, history, chunks, memory)` returning
    ``list[Message]``.

* Plan §10 (new):
    ``ContextBudget(cfg=BudgetConfig(...), tokenizer=..., compactor=...)``
    — exposes :py:meth:`pack_messages(messages, extras)` returning a
    :class:`PackedContext`.

Both modes share the same internal :class:`Tokenizer`.

Run-time state diagram (ASCII):

  Construction path — `ContextBudget(...)`:

    ContextBudget(max_tokens, reserve, cfg?, tokenizer?, compactor?)
                    |
                    v
    +-----------------------------------+
    | set _max, _reserve from legacy    |
    | defaults/args                      |
    +------------------+----------------+
                 |
          +----------+-----------+
          | cfg is provided?     |
          +----------+-----------+
            yes                no
             |                  |
             v                  v
    +-----------------------+   +-----------------------+
    | self.cfg = cfg        |   | self.cfg = BudgetConfig|
    | _max = cfg.model_window|  | (model_window=_max,    |
    | _reserve =            |   |  output_reserve=_reserve,
    |   cfg.output_reserve  |   |  safety_pad=0)         |
    |   + cfg.safety_pad    |   +-----------------------+
    +-----------+-----------+
            |
            v
    +-----------------------------------+
    | tokenizer provided?               |
    +-----------+-----------------------+
        yes     | no
         |      v
         |   cfg.tokenizer_kind == "tiktoken" ?
         |      | yes                     | no
         |      v                         v
         |  TiktokenTokenizer        HeuristicTokenizer
         v
    use injected tokenizer
            |
            v
    +-----------------------------------+
    | scor = MessageScorer()            |
    | comp = injected compactor or None |
    +-----------------------------------+

  Legacy packing path — `pack(system, history, chunks, memory)`:

    cap = _max - _reserve
        |
        v
    keep system first (always)
        |
        v
    include history newest-first until cap
        |
        v
    include memory newest-first until cap
        |
        v
    include chunks in order until cap
        |
        v
    if chunks kept: append one user message with joined chunks
        |
        v
    return list[Message]

  Plan §10 packing path — `pack_messages(messages, extras)`:

    normalize all_msgs = messages + extras
        |
        v
    empty? -> return PackedContext([], used_tokens=0, dropped=0)
        |
        v
    score each msg with MessageScorer + token estimate
        |
        v
    sort by score desc, greedily keep within budget_tokens()
        |
        v
    kept = original-order kept subset
    dropped = remainder
        |
        v
    dropped and compactor available?
        | yes
        v
    summary = compactor.compact(dropped)
    if summary: prepend summary to kept
        |
        v
    return PackedContext(messages=kept, used_tokens=used, dropped=len(dropped))

Optional / default-constructed collaborators:

  Constructor args
    max_tokens   int = 16000             legacy window size
    reserve      int = 2000              legacy output reserve
    cfg          BudgetConfig | None      if set, overrides _max/_reserve
    tokenizer    Tokenizer | None         injected tokenizer wins
    compactor    Compactor | None         used only in pack_messages() when
                            dropped messages exist

  Built internally
    cfg          BudgetConfig             default-built when cfg is None
    tok          Tokenizer                chosen in this order:
                            injected tokenizer ->
                            TiktokenTokenizer (if cfg says so) ->
                            HeuristicTokenizer fallback
    scor         MessageScorer            always default-constructed
    comp         Compactor | None         pass-through from ctor

Quick helper behavior:
    estimate(text)          token count via `tok`
    budget_tokens()         `_max - _reserve`
    fits(text, used=0)      whether text + reserve fits window
    trim(items)             prefix-fit list[str] under budget
"""
from __future__ import annotations

from agent.budget.compactor import Compactor
from agent.budget.scorer import MessageScorer
from agent.budget.tokenizer import (
    HeuristicTokenizer, TiktokenTokenizer, Tokenizer,
)
from agent.budget.types import BudgetConfig, PackedContext
from agent.llm.base import Message


class ContextBudget:
    """Pack messages + extras into the model window without overflow."""

    # ------------------------------------------------------------------
    # construction
    # ------------------------------------------------------------------

    def __init__(self,
                 max_tokens: int = 16_000,
                 reserve:    int = 2_000,
                 *,
                 cfg:       BudgetConfig | None = None,
                 tokenizer: Tokenizer    | None = None,
                 compactor: Compactor    | None = None) -> None:
        self._max     = int(max_tokens)
        self._reserve = int(reserve)

        if cfg is not None:
            self.cfg = cfg
            self._max     = cfg.model_window
            self._reserve = cfg.output_reserve + cfg.safety_pad
        else:
            self.cfg = BudgetConfig(
                model_window=self._max,
                output_reserve=self._reserve,
                safety_pad=0,
            )

        if tokenizer is not None:
            self.tok: Tokenizer = tokenizer
        elif self.cfg.tokenizer_kind == "tiktoken":
            self.tok = TiktokenTokenizer(self.cfg.encoding)
        else:
            self.tok = HeuristicTokenizer()
        self.scor = MessageScorer()
        self.comp = compactor

    # ------------------------------------------------------------------
    # introspection
    # ------------------------------------------------------------------

    def estimate(self, text: str) -> int:
        return self.tok.count(text or "")

    def budget_tokens(self) -> int:
        return self._max - self._reserve

    def fits(self, text: str, used: int = 0) -> bool:
        return used + self.estimate(text) + self._reserve <= self._max

    def trim(self, items: list[str]) -> list[str]:
        used = 0
        out: list[str] = []
        for it in items:
            t = self.estimate(it)
            if used + t + self._reserve > self._max:
                break
            out.append(it)
            used += t
        return out

    # ------------------------------------------------------------------
    # legacy pack(system, history, chunks, memory) — preserved verbatim
    # ------------------------------------------------------------------

    def pack(
        self,
        system:  str,
        history: list[Message] | None = None,
        chunks:  list[str]     | None = None,
        memory:  list[Message] | None = None,
    ) -> list[Message]:
        """Assemble messages under the token budget (legacy API).

        Order of preservation (highest priority first, dropped last):

          1. ``system`` prompt (always kept; truncated only as last resort).
          2. Most recent ``history`` turns (kept newest-first).
          3. Most recent ``memory`` turns (kept after history).
          4. Retrieved ``chunks`` (kept in order, dropped tail-first).
        """
        cap = self._max - self._reserve
        used = self.estimate(system)
        out: list[Message] = [Message("system", system)]

        kept_hist: list[Message] = []
        for m in reversed(history or []):
            t = self.estimate(m.content or "")
            if used + t > cap:
                break
            kept_hist.append(m)
            used += t
        out.extend(reversed(kept_hist))

        kept_mem: list[Message] = []
        for m in reversed(memory or []):
            t = self.estimate(m.content or "")
            if used + t > cap:
                break
            kept_mem.append(m)
            used += t
        out.extend(reversed(kept_mem))

        kept_chunks: list[str] = []
        for c in (chunks or []):
            t = self.estimate(c)
            if used + t > cap:
                break
            kept_chunks.append(c)
            used += t
        if kept_chunks:
            out.append(Message("user", "\n\n---\n\n".join(kept_chunks)))
        return out

    # ------------------------------------------------------------------
    # plan §10 pack_messages(messages, extras) → PackedContext
    # ------------------------------------------------------------------

    def pack_messages(self,
                      messages: list[dict],
                      extras:   list[dict] | None = None) -> PackedContext:
        """Pack a list of role/content dicts under the budget.

        Strategy:
            1. Score every message with :class:`MessageScorer`.
            2. Sort descending by score; greedily admit until the cap fills.
            3. Restore original order; if anything was dropped, ask the
               :class:`Compactor` for a single rolling-summary message
               and prepend it before the first surviving message.
        """
        cap = self.budget_tokens()
        all_msgs = list(messages or []) + list(extras or [])
        if not all_msgs:
            return PackedContext(messages=[], used_tokens=0, dropped=0)

        total = len(all_msgs)
        scored: list[tuple[int, float, dict, int]] = []
        for i, m in enumerate(all_msgs):
            t = self.estimate(str(m.get("content") or ""))
            s = self.scor.score(m, i, total)
            scored.append((i, s, m, t))

        scored.sort(key=lambda x: x[1], reverse=True)
        keep_idx: set[int] = set()
        used = 0
        for i, _s, _m, t in scored:
            if used + t > cap:
                continue
            keep_idx.add(i)
            used += t

        kept    = [all_msgs[i] for i in range(total) if i in keep_idx]
        dropped = [all_msgs[i] for i in range(total) if i not in keep_idx]

        if dropped and self.comp is not None:
            summary = self.comp.compact(dropped)
            if summary:
                kept.insert(0, summary)
                used += self.estimate(summary.get("content", ""))

        return PackedContext(messages=kept,
                             used_tokens=used,
                             dropped=len(dropped))
