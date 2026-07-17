"""memory/conversation.py — `ConversationMemory` (plan §6.5, orchestrator).

Composes :class:`ShortTermMemory`, :class:`Summariser`,
:class:`EpisodicMemory`, and :class:`FactStore` into the ``messages``
list every agent turn passes to the LLM.

Two construction modes are supported:

1. **Legacy JSONL** (existing call sites — :class:`agent.cli.CLI`,
   :class:`agent.core.loop.AgentLoop`, every test in
   ``test_step09_12_rewire.py``)::

       ConversationMemory(path: Path | str, max_turns: int = 200)

   Stores :class:`agent.llm.base.Message` rows in a JSONL ring buffer.
   Exposes :meth:`append` / :meth:`recent` returning ``list[Message]``.

2. **Orchestrator** (plan §6, new code)::

       ConversationMemory(cfg=MemoryConfig(...),
                          *, store=..., embedder=..., llm=...)

   Stores :class:`Turn` rows in SQLite, with episodic recall, rolling
   summary, and a facts store. Exposes :meth:`context_for(query)`
   returning ``list[dict]`` ready to splice into the LLM prompt.

The two modes never collide: each :meth:`append` / :meth:`recent` call
checks ``self._mode`` and dispatches to the right backend.

Run-time state diagram (ASCII):

  Construction path — `ConversationMemory(...)`:

      ConversationMemory(path?, max_turns=200, cfg?, store?, embedder?, llm?, indent?)
                              |
                   +----------+----------+
                   | cfg or path is      |
                   | MemoryConfig?       |
                   +----------+----------+
                        yes             no  (path is str/Path)
                         |               |
                         v               v
              _init_orchestrator()   _init_jsonl(path, max_turns)
                         |               |
              +----------+          +-----------+
              | SQLite db (WAL)     | JSONL ring
              | ShortTermMemory     | _mode="jsonl"
              | FactStore           | all §6 slots = None
              | EpisodicMemory?     |
              |   (needs store+emb) |
              | Summariser?         |
              |   (needs llm)       |
              +----------+          +-----------+
                         |               |
                         v               v
                    _mode="orchestrator"  _mode="jsonl"

  `append(item)` — both modes:

      item = Message | Turn
              |
     +--------+--------+
     |                 |
  jsonl mode      orchestrator mode
     |                 |
  _jsonl_append    _message_to_turn() if needed
  (cap 64K chars,  short.append(turn)
   rotate > 50MB)  epis.remember() if role in
     |              (assistant|tool) and epis set
     v              every N turns:
  write to JSONL     sumry.summarise(short.recent())
  ring-buffer        → _summary_cache
                     |
                     v
                 (nothing returned)

  `recent(n)` — both modes:

      jsonl mode  → _jsonl_recent(n)  → list[Message]   (from JSONL)
      orchestr.   → short.recent(n)   → list[Turn]       (from SQLite)

  `context_for(query)` — orchestrator only:

      orchestrator only; raises RuntimeError in jsonl mode
              |
              v
      +-----------------------------+
      | 1. facts.get_all()          |  → {"role":"system","content":"Pinned…"}
      +-----------------------------+
              |
              v
      +-----------------------------+
      | 2. _summary_cache?          |  → {"role":"system","content":"Summary…"}
      +-----------------------------+
              |
              v
      +-----------------------------+
      | 3. epis.recall(query, k)?   |  → {"role":"system","content":"Recalled…"}
      +-----------------------------+
              |
              v
      +-----------------------------+
      | 4. short.recent()           |  → [{"role":t.role,"content":t.content}]
      +-----------------------------+
              |
              v
      return list[dict]  (spliced into LLM prompt by caller)

Optional / default-constructed collaborators:

  Constructor args
    path         Path|str|None      required for jsonl mode
    max_turns    int = 200          ring-buffer depth (jsonl)
    cfg          MemoryConfig|None  required for orchestrator mode
    store        Any = None         VectorStore for EpisodicMemory
                                    (orchestrator only; epis disabled if None)
    embedder     Any = None         Embedder for EpisodicMemory
                                    (orchestrator only; epis disabled if None)
    llm          Any = None         LLMClient for Summariser
                                    (orchestrator only; sumry disabled if None)
    indent       int|None = None    jsonl pretty-print indent; None = compact

  Built internally — jsonl mode
    _mode        "jsonl"
    _path        Path               JSONL file (parent dirs auto-created)
    _max         int                copy of max_turns
    short/epis/facts/sumry/cfg  all set to None

  Built internally — orchestrator mode
    _mode        "orchestrator"
    _con         sqlite3.Connection WAL-mode shared DB
    short        ShortTermMemory    SQLite-backed, window=cfg.short_window
    facts        FactStore          SQLite-backed (same conn)
    epis         EpisodicMemory|None  only when store+embedder provided
    sumry        Summariser|None      only when llm provided
    _summary_cache  str = ""
    _turns_since_summary  int = 0

  JSONL rotation:  file > 50 MB → rotate: re-read last `_max` turns
                   and overwrite file.
  Content cap:     each record's content capped at 64 000 chars before
                   writing (≈16K tokens) to bound on-disk growth.
"""
from __future__ import annotations

import json
import sqlite3
import ast
from dataclasses import asdict, is_dataclass
from pathlib import Path

from agent.llm.base import Message, ToolCall
from agent.memory.episodic import EpisodicMemory
from agent.memory.facts import FactStore
from agent.memory.short_term import ShortTermMemory
from agent.memory.summariser import Summariser
from agent.memory.types import MemoryConfig, Turn


class ConversationMemory:
    """Facade over the four §6 sub-stores; legacy JSONL ring buffer alias."""

    # ------------------------------------------------------------------
    # Construction — both modes
    # ------------------------------------------------------------------

    def __init__(
        self,
        path: Path | str | None = None,
        max_turns: int          = 200,
        *,
        cfg:      MemoryConfig | None = None,
        store=None,
        embedder=None,
        llm=None,
        indent:   int | None = None,
    ) -> None:
        # ``indent`` only applies to JSONL mode (legacy on-disk transcript).
        # ``None`` keeps strict one-record-per-line JSONL (default & test
        # assumption); a positive int pretty-prints each record across
        # multiple lines for human inspection. The reader auto-detects.
        self._indent = indent if (indent is not None and indent > 0) else None
        if cfg is not None:
            self._init_orchestrator(cfg, store, embedder, llm)
        elif isinstance(path, MemoryConfig):
            # Allow `ConversationMemory(MemoryConfig(...), ...)`-style.
            self._init_orchestrator(path, store, embedder, llm)
        else:
            if path is None:
                raise TypeError(
                    "ConversationMemory: pass either a JSONL `path` or `cfg=MemoryConfig(...)`."
                )
            self._init_jsonl(path, max_turns)

    # ------------------------------------------------------------------
    # Mode 1 — legacy JSONL ring buffer (back-compat)
    # ------------------------------------------------------------------

    def _init_jsonl(self, path: Path | str, max_turns: int) -> None:
        self._mode  = "jsonl"
        self._path  = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._max   = int(max_turns)
        # Stub the orchestrator slots so attribute access doesn't fail.
        self.short  = None
        self.epis   = None
        self.facts  = None
        self.sumry  = None
        self.cfg    = None

    # ------------------------------------------------------------------
    # Mode 2 — plan §6 orchestrator
    # ------------------------------------------------------------------

    def _init_orchestrator(self, cfg: MemoryConfig,
                            store, embedder, llm) -> None:
        self._mode = "orchestrator"
        self.cfg   = cfg
        self._path = None
        self._max  = cfg.short_window

        db_path = Path(cfg.db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        # One connection shared across short-term + facts so SQLite
        # journaling lines up.
        self._con = sqlite3.connect(db_path, isolation_level=None,
                                     check_same_thread=False)
        self._con.execute("PRAGMA journal_mode=WAL")

        self.short = ShortTermMemory(self._con, cfg.short_window)
        self.facts = FactStore(self._con)
        self.epis  = EpisodicMemory(store, embedder) if (store is not None and embedder is not None) else None
        self.sumry = Summariser(llm) if llm is not None else None
        self._summary_cache: str = ""
        self._turns_since_summary: int = 0

    # ------------------------------------------------------------------
    # append() — overloaded over Message and Turn
    # ------------------------------------------------------------------

    def append(self, item) -> None:
        if self._mode == "jsonl":
            if not isinstance(item, Message):
                raise TypeError(
                    "ConversationMemory(jsonl).append() expects a Message; got "
                    f"{type(item).__name__}"
                )
            self._jsonl_append(item)
            return

        # Orchestrator mode: accept Turn *or* Message.
        turn = item if isinstance(item, Turn) else self._message_to_turn(item)
        self.short.append(turn)
        if self.epis is not None and turn.role in ("assistant", "tool"):
            self.epis.remember(turn)
        # Roll a fresh summary every N turns.
        self._turns_since_summary += 1
        if (self.sumry is not None
                and self._turns_since_summary >= self.cfg.summary_every):
            self._summary_cache = self.sumry.summarise(self.short.recent())
            self._turns_since_summary = 0

    # ------------------------------------------------------------------
    # recent() — return shape mirrors the input mode
    # ------------------------------------------------------------------

    def recent(self, n: int | None = None) -> list:
        if self._mode == "jsonl":
            return self._jsonl_recent(n)
        return self.short.recent(n)

    # ------------------------------------------------------------------
    # context_for() — orchestrator-only; the §6 contract method
    # ------------------------------------------------------------------

    def context_for(self, query: str) -> list[dict]:
        """Compose facts + summary + episodic recall + recent turns into a
        ``list[{"role", "content"}]`` ready to splice into the LLM prompt.

        Order (oldest → newest, the order the LLM sees them):

          1. system: pinned facts (if any)
          2. system: rolling summary  (if any)
          3. system: episodic recall  (if any)
          4. raw last-N turns         (always)
        """
        if self._mode != "orchestrator":
            raise RuntimeError(
                "context_for() is only available in orchestrator mode "
                "(construct with cfg=MemoryConfig(...))"
            )
        msgs: list[dict] = []

        all_facts = self.facts.get_all()
        if all_facts:
            text = "Pinned facts:\n" + "\n".join(
                f"- {k}: {v}" for k, v in all_facts.items()
            )
            msgs.append({"role": "system", "content": text})

        if self._summary_cache:
            msgs.append({"role": "system",
                          "content": f"Conversation summary:\n{self._summary_cache}"})

        if self.epis is not None and query:
            recalled = self.epis.recall(query, k=self.cfg.episodic_top_k)
            if recalled:
                text = "Recalled from earlier:\n" + "\n".join(
                    f"- ({t.role}) {t.content[:300]}" for t in recalled
                )
                msgs.append({"role": "system", "content": text})

        for t in self.short.recent():
            msgs.append({"role": t.role, "content": t.content})
        return msgs

    # ------------------------------------------------------------------
    # JSONL backend (legacy)
    # ------------------------------------------------------------------

    def _jsonl_append(self, msg: Message) -> None:
        # Cap absurdly large tool results before they hit disk. A single
        # recursive search or read of node_modules can be hundreds of MB
        # and serves no purpose in long-term memory.
        encoded = self._encode(msg)
        max_chars = 64_000  # ~16K tokens — plenty for context, bounded
        c = encoded.get("content")
        if isinstance(c, str) and len(c) > max_chars:
            encoded["content"] = c[:max_chars] + f"\n…[truncated {len(c) - max_chars} chars]"
        if self._indent is None:
            payload = json.dumps(encoded, ensure_ascii=False) + "\n"
        else:
            # Pretty-printed records remain valid JSON; the reader uses
            # ``raw_decode`` so leading/trailing whitespace is fine.
            # Also inflate stringified dicts/lists (e.g. tool results
            # repr'd as ``"{'hits': [...]}"``) into nested JSON so the
            # human-readable transcript actually breaks across lines.
            inflated = self._inflate_for_human(encoded)
            payload = json.dumps(inflated, ensure_ascii=False, indent=self._indent) + "\n"
        with self._path.open("a", encoding="utf-8") as f:
            f.write(payload)
        # Rotate when the file gets large. Keep the last `_max` turns.
        try:
            if self._path.stat().st_size > 50 * 1024 * 1024:
                self._jsonl_rotate()
        except OSError:
            pass

    @classmethod
    def _inflate_for_human(cls, rec: dict) -> dict:
        """Return a copy of ``rec`` rewritten for pretty-print readability.

        Two transformations are applied recursively to ``content`` and
        every ``tool_calls[*].arguments`` payload:

        1. Stringified Python dict/list values (e.g. tool results that
           landed as ``"{'hits': [...]}"``) are parsed via JSON or
           :func:`ast.literal_eval` so they nest as real JSON.
        2. Any string containing newlines is replaced with
           ``{"_lines": [<one entry per line>]}`` so :func:`json.dumps`
           with ``indent=`` actually breaks it across lines instead of
           emitting one escaped ``\\n``-laden blob.

        The reverse — :meth:`_collapse_lines` — runs in :meth:`_decode`
        so downstream callers always see plain strings.
        """
        out = dict(rec)
        if "content" in out:
            out["content"] = cls._humanize(out["content"])
        tcs = out.get("tool_calls") or []
        new_tcs = []
        for tc in tcs:
            tc2 = dict(tc) if isinstance(tc, dict) else tc
            if isinstance(tc2, dict) and "arguments" in tc2:
                tc2["arguments"] = cls._humanize(tc2["arguments"])
            new_tcs.append(tc2)
        if new_tcs:
            out["tool_calls"] = new_tcs
        return out

    @classmethod
    def _humanize(cls, value):
        """Recursively beautify ``value`` for human-readable JSONL.

        Strings that look like a Python literal dict/list are parsed and
        recursed into. Strings with newlines are wrapped in
        ``{"_lines": [...]}``. Other types are returned unchanged.
        """
        if isinstance(value, str):
            parsed = cls._maybe_parse(value)
            if parsed is not value:  # _maybe_parse returned a structure
                return cls._humanize(parsed)
            if "\n" in value:
                return {"_lines": value.splitlines(keepends=True)}
            return value
        if isinstance(value, dict):
            return {k: cls._humanize(v) for k, v in value.items()}
        if isinstance(value, list):
            return [cls._humanize(v) for v in value]
        return value

    @classmethod
    def _collapse_lines(cls, value):
        """Inverse of :meth:`_humanize`: turn ``{"_lines": [...]}`` back
        into the original joined string. Walks nested containers."""
        if isinstance(value, dict):
            if (set(value.keys()) == {"_lines"}
                    and isinstance(value["_lines"], list)
                    and all(isinstance(x, str) for x in value["_lines"])):
                return "".join(value["_lines"])
            return {k: cls._collapse_lines(v) for k, v in value.items()}
        if isinstance(value, list):
            return [cls._collapse_lines(v) for v in value]
        return value

    @staticmethod
    def _maybe_parse(s: str):
        """Parse ``s`` as JSON or Python-literal ``dict``/``list``.

        Tool results in this codebase are emitted via ``str(result)``
        (Python repr — single-quoted), so JSON parsing fails and we
        fall back to :func:`ast.literal_eval`. Anything else returns
        the original string unchanged.
        """
        s_strip = s.lstrip()
        if not s_strip or s_strip[0] not in "{[":
            return s
        try:
            return json.loads(s)
        except (ValueError, TypeError):
            pass
        try:
            v = ast.literal_eval(s)
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
            return s
        return v if isinstance(v, (dict, list)) else s
        # Rotate when the file gets large. Keep the last `_max` turns.
        try:
            if self._path.stat().st_size > 50 * 1024 * 1024:
                self._jsonl_rotate()
        except OSError:
            pass

    def _jsonl_rotate(self) -> None:
        """Trim the JSONL file to the last `_max` records in place.

        Records are streamed via :class:`json.JSONDecoder` so the file
        stays valid whether records are one-per-line or pretty-printed.
        """
        try:
            text = self._path.read_text(encoding="utf-8")
        except OSError:
            return
        records = list(self._iter_records(text))[-self._max:]
        tmp = self._path.with_suffix(self._path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for rec in records:
                if self._indent is None:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                else:
                    f.write(json.dumps(rec, ensure_ascii=False, indent=self._indent) + "\n")
        tmp.replace(self._path)

    def _jsonl_recent(self, n: int | None) -> list[Message]:
        if not self._path.exists():
            return []
        text = self._path.read_text(encoding="utf-8")
        records = list(self._iter_records(text))[-(n or self._max):]
        return [self._decode(r) for r in records]

    @staticmethod
    def _iter_records(text: str):
        """Yield top-level JSON objects from ``text``.

        Tolerates both strict JSONL (one record per line) and pretty-
        printed records separated by whitespace. Malformed records are
        skipped silently rather than crashing the agent loop.
        """
        decoder = json.JSONDecoder()
        i, n = 0, len(text)
        while i < n:
            while i < n and text[i].isspace():
                i += 1
            if i >= n:
                break
            try:
                obj, end = decoder.raw_decode(text, i)
            except ValueError:
                nl = text.find("\n", i)
                if nl == -1:
                    break
                i = nl + 1
                continue
            yield obj
            i = end

    @staticmethod
    def _encode(msg: Message) -> dict:
        d = dict(msg.__dict__)
        tcs = d.get("tool_calls") or []
        d["tool_calls"] = [asdict(tc) if is_dataclass(tc) else dict(tc) for tc in tcs]
        return d

    @classmethod
    def _decode(cls, d: dict) -> Message:
        # Reverse the pretty-print transformation: collapse any
        # ``{"_lines": [...]}`` wrappers back into joined strings, then
        # re-stringify any structured ``content`` / ``arguments`` so
        # downstream callers always see plain strings.
        d = cls._collapse_lines(d) if isinstance(d, dict) else d
        tcs = d.get("tool_calls") or []
        content = d.get("content", "")
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        norm_tcs = []
        for tc in tcs:
            if not isinstance(tc, dict):
                norm_tcs.append(tc)
                continue
            args = tc.get("arguments")
            if not isinstance(args, (str, dict)):
                tc = {**tc, "arguments": json.dumps(args, ensure_ascii=False)}
            norm_tcs.append(tc)
        return Message(
            role=d["role"],
            content=content,
            name=d.get("name"),
            tool_call_id=d.get("tool_call_id"),
            tool_calls=[ToolCall(**tc) for tc in norm_tcs],
        )

    @staticmethod
    def _message_to_turn(m) -> Turn:
        if isinstance(m, Message):
            return Turn(role=m.role, content=m.content or "", tool=m.name)
        # Best-effort: dict-like
        return Turn(role=str(getattr(m, "role", "user")),
                     content=str(getattr(m, "content", "")),
                     tool=getattr(m, "name", None))
