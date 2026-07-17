"""
core/loop.py — `AgentLoop`. Bounded ReAct tool-calling loop.

Agentic properties (this is a real agent, not a chatbot wrapper):

  +-----------------------------------------------------------+
  |  goal/task input  ......... CLI argv / REPL line          |
  |  planning option  ......... Planner (opt-in via --planner)|
  |  bounded ReAct loop ....... AgentLoop.run, max_steps cap  |
  |  tool calling ............. ToolRegistry.dispatch         |
  |  file read/write/edit ..... ReadFileTool, WriteFileTool,  |
  |                             ApplyPatchTool, Edit*Tool     |
  |  shell execution .......... RunShellTool + Sandbox        |
  |  RAG search ............... RagPipeline + RagSearchTool   |
  |  memory / sessions ........ ConversationMemory,           |
  |                             SessionStore (resumable)      |
  |  safety gate .............. SafetyGate + PermissionPolicy |
  |  sandbox .................. LocalSandbox | DockerSandbox  |
  |  telemetry ................ TelemetryLogger (JSONL)       |
  |  retry / resilience ....... ResilientLLM, PromptCache,    |
  |                             RedactingLLM, TracingLLM      |
  +-----------------------------------------------------------+

Agentic diagram (ASCII):

         user goal / task
                |
                v
   +---------------------------+
   |  Planner (optional)       |   goal -> ordered steps
   +-------------+-------------+
                 |
                 v
   +---------------------------+   recall prior turns
   |  Memory + Session + Budget|   pack within context window
   +-------------+-------------+
                 |
                 v
   +---------------------------+
   |        LLM reason         |   pick: answer | tool_calls
   +------+-------------+------+
          |             |
   answer |             | tool_calls
          v             v
   +-----------+   +---------------------------+
   | final out |   |  ToolRegistry.dispatch    |
   +-----------+   |   - safety gate           |
                   |   - sandbox / approver    |
                   |   - read / write / shell  |
                   |   - rag_search / git / ast|
                   +-------------+-------------+
                                 |
                                 v
                   observation -> append to history
                                 -> telemetry + session log
                                 |
                                 +-- loop back to "LLM reason"
                                     until answered or max_steps

Run-time state diagram (ASCII):

    CLI._run_once(task)
            |
            v
    +---------------------------+
    |  AgentLoop.run(user_task) |
    +-------------+-------------+
                  |
                  v
    +---------------------------+      sessions.new() if injected →
    |  open session (optional)  |      append {"event":"start", task}
    +-------------+-------------+
                  |
                  v
    +---------------------------+   yes   planner.make_plan(task)
    |  planner attached? -------|──────►  → plan.steps prepended to
    +-------------+-------------+         system prompt as "## Plan"
                  | no                    (best-effort; never blocks)
                  v
    +---------------------------+      memory.append(user_msg) so
    |  seed history = [user]    |      the turn survives crashes
    +-------------+-------------+
                  |
                  v
    +===========================+  ◄── step loop: 1..max_steps ───┐
    |  _pack(history, system)   |   build msgs:                   |
    |    system + memory recall |     - drop tool/tool_call turns |
    |    + in-loop history,     |       from cross-session memory |
    |    fitted via             |     - ensure first non-system   |
    |    ContextBudget.pack     |       msg is "user"             |
    +-------------+-------------+                                 |
                  |                                               |
                  v                                               |
    +---------------------------+                                 |
    |  llm.chat(msgs, tools,    |                                 |
    |   temp, max_tokens) → resp|                                 |
    +-------------+-------------+                                 |
                  |                                               |
        +---------+----------+                                    |
        |                    |                                    |
        v                    v                                    |
   no tool_calls         has tool_calls                           |
        |                    |                                    |
        v                    v                                    |
   append assistant   append assistant(tool_calls)                |
   to history+memory  to history+memory                           |
        |                    |                                    |
        |                    v                                    |
        |        for each call:                                   |
        |          registry.dispatch(name, args) → ToolResult     |
        |          log entry + telemetry "loop.tool"              |
        |          sessions.append({"event":"tool", ...})         |
        |          append tool message (data or "ERROR: ...")     |
        |                    |                                    |
        |                    └─────────────► next step ───────────┘
        v
   emit "loop.answered"
   sessions.append({"event":"done","halted":"answered"})
        |
        v
   return LoopResult(final, steps, tool_log,
                     halted="answered", plan, session_id)

If the loop exhausts max_steps without a tool-free reply:
   emit "loop.max_steps"
   sessions.append({"event":"done","halted":"max_steps"})
   return LoopResult("", max, tool_log, halted="max_steps", ...)

Halted values: "answered" | "max_steps" | "no_progress" | "error".

Optional collaborators (all may be None):
  memory     ConversationMemory  — persist user/assistant/tool turns
  budget     ContextBudget       — fit each request to model window
  planner    Planner             — upfront task decomposition
  sessions   SessionStore        — append-only event log per run
  approver   Approver            — held for downstream tools
  telemetry  TelemetryLogger     — structured event sink
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from agent.core.budget import ContextBudget
from agent.core.planner import Planner
from agent.llm.base import LLMClient, Message
from agent.memory.conversation import ConversationMemory
from agent.memory.session import SessionStore
from agent.review.approval import Approver
from agent.telemetry.logger import TelemetryLogger
from agent.tools.registry import ToolRegistry


@dataclass
class LoopResult:
    final:    str
    steps:    int
    tool_log: list[dict]
    halted:   str           # "answered" | "max_steps" | "no_progress" | "error"
    plan:     list[str] | None = None
    session_id: str | None = None


class AgentLoop:
    """Bounded ReAct-style tool-calling loop.

    1) ask the LLM with current message stack + tool schemas
    2) if it emits tool_calls, dispatch via registry, append tool messages, loop
    3) else stop and return its content

    Optional dependencies:

    * ``memory``    \u2014 :class:`ConversationMemory` to persist user/assistant turns
      across CLI invocations (Step 12).
    * ``budget``    \u2014 :class:`ContextBudget` to cap each LLM payload
      (Step 11). When provided, a fresh ``budget.pack(system, history, memory)``
      is computed at every step so the loop never blows the model window.
    * ``planner``   \u2014 :class:`Planner`. If supplied, the loop first asks it to
      decompose the task, prepends the plan to the system prompt, and records
      the plan on :class:`LoopResult` (Step 22).
    * ``sessions``  \u2014 :class:`SessionStore`. If supplied, the loop opens a
      session at start and appends ``start``/``tool``/``done``/``error``
      events for each run (Step 20).
    * ``approver``  \u2014 :class:`Approver`. Held by reference for symmetry with
      tools that consume it; the loop itself does not call it but exposes it
      for downstream introspection (Step 24).

    print(f"model response: {resp}")
    ===============================
    LLMResponse(
        content="",
        tool_calls=[
            ToolCall(
                id="call_4apVtMjsSwtrZbmHZIst7ghj",
                name="run_shell",
                arguments={
                    "cmd": "django-admin startproject myproject"
                },
            )
        ],
        usage={
            "prompt_tokens": 1812,
            "completion_tokens": 19,
            "total_tokens": 1831,
            "prompt_tokens_details": {
                "cached_tokens": 0,
                "audio_tokens": 0,
            },
            "completion_tokens_details": {
                "reasoning_tokens": 0,
                "audio_tokens": 0,
                "accepted_prediction_tokens": 0,
                "rejected_prediction_tokens": 0,
            },
        },
        model="gpt-4o-mini-2024-07-18",
    )

    """

    def __init__(
        self,
        llm:           LLMClient,
        registry:      ToolRegistry,
        system_prompt: str,
        max_steps:     int = 12,
        telemetry:     TelemetryLogger | None = None,
        memory:        ConversationMemory | None = None,
        budget:        ContextBudget      | None = None,
        planner:       Planner            | None = None,
        sessions:      SessionStore       | None = None,
        approver:      Approver           | None = None,
        max_tokens:    int = 8192,
        temperature:   float = 0.2,
    ) -> None:
        self._llm     = llm
        self._reg     = registry
        self._system  = system_prompt
        self._max     = max_steps
        self._log_sink = telemetry
        self._memory  = memory
        self._budget  = budget
        self._planner  = planner
        self._sessions = sessions
        self._approver = approver
        self._max_tokens  = max_tokens
        self._temperature = temperature

    def run(self, user_task: str) -> LoopResult:
        # Open a session if a SessionStore was injected.
        sid = self._sessions.new() if self._sessions is not None else None
        if self._sessions is not None and sid is not None:
            self._sessions.append(sid, {"event": "start", "task": user_task[:500]})

        # Optional planning pass: decompose into steps and inject into system prompt.
        plan_steps: list[str] | None = None
        # Universal tool-usage rules to reduce malformed edit calls across tasks.
        edit_rules = (
            "\n\n## Universal file-edit rules\n"
            "- Use create_file(path, content) for new files.\n"
            "- Use edit_search_replace only with valid SEARCH/REPLACE blocks.\n"
            "- SEARCH must be non-empty and copied exactly from current file text.\n"
            "- Never use placeholders like '...' inside SEARCH.\n"
            "- If exact text is unknown, call read_file first, then edit."
        )
        system_prompt = f"{self._system}{edit_rules}"
        print("\n is self._planner: ? ", self._planner)
        if self._planner is not None:
            try:
                print(f"\n\nPlanner received user_task:\n{user_task}\n")
                plan = self._planner.make_plan(user_task)
                plan_steps = list(plan.steps)
                # print(f"\n\nPlanner made plan:\nGoal: {plan.goal}\n\nSteps:\n- " + "\n- ".join(plan_steps))
                self._emit("plan.made", goal=plan.goal, steps=plan_steps)

                if self._sessions is not None and sid is not None:
                    self._sessions.append(sid, {"event": "plan", "goal": plan.goal, "steps": plan_steps})

                if plan_steps:
                    # Keep this guidance in the system prompt so the model
                    # treats planner steps as actions it must execute itself.
                    bullets = "\n".join(f"  {i+1}. {s}" for i, s in enumerate(plan_steps))
                    system_prompt = (
                        f"{system_prompt}\n\n"
                        f"## Plan to execute (YOU run these via tools)\n"
                        f"Goal: {plan.goal}\n\n"
                        f"Steps:\n{bullets}\n\n"
                        f"These steps are instructions for YOU, the agent. Execute "
                        f"each one by calling the appropriate tool (run_shell, "
                        f"read_file, edit_search_replace, create_file, ...). "
                        f"If a step reads like advice to the human user (e.g. "
                        f"\"open a terminal\", \"run X in your terminal\"), "
                        f"reinterpret it as a `run_shell` call and execute it. "
                        f"Never tell the user to run a command; call `run_shell` "
                        f"yourself."
                    )
            
                    # print(f"\n\n=================================================\n"
                    #       f"System prompt after plan injection:\n{system_prompt}\n"
                    #       f"===================================================\n")

            except Exception as e:  # planner is best-effort; never block the loop
                self._emit("plan.failed", error=str(e))

        # Persist the user turn at the start so memory survives crashes.
        user_msg = Message("user", user_task)
        if self._memory is not None:
            self._memory.append(user_msg)

        # `history` is the in-loop turn buffer (system is prepended by _pack).
        history: list[Message] = [user_msg]
        log: list[dict] = []
        # Step-by-step loop execution:
        # 1) Build request messages from system prompt + history (+ recalled memory).
        # 2) Ask the model for either a final answer or tool calls.
        # 3) If no tool calls, persist answer, emit completion events, and return.
        # 4) If tool calls exist, run each tool and append tool outputs to history.
        # 5) Repeat until answered or max_steps is reached.
        for step in range(1, self._max + 1):
            msgs = self._pack(history, system_prompt)
            
            print(f"\n=== Step {step} started ===")
            # print("msg: \n", msgs)

            resp = self._llm.chat(
                msgs,
                tools=self._reg.schemas(),
                temperature=self._temperature,
                max_tokens=self._max_tokens,
            )

            print(f"LLM model response: \n{resp}\n")

            if not resp.tool_calls:
                final = Message("assistant", resp.content)
                history.append(final)
                
                if self._memory is not None:
                    self._memory.append(final)
                
                self._emit("loop.answered", step=step, content_len=len(resp.content or ""))

                if self._sessions is not None and sid is not None:
                    self._sessions.append(sid, {
                        "event": "done", "halted": "answered",
                        "steps": step, "tool_log": log,
                    })
                return LoopResult(resp.content, step, log, "answered", plan=plan_steps, session_id=sid)
            
            assistant_call = Message("assistant", resp.content or "", tool_calls=resp.tool_calls)
            history.append(assistant_call)

            if self._memory is not None:
                self._memory.append(assistant_call)

            for call in resp.tool_calls:
                result = self._reg.dispatch(call.name, call.arguments)
                entry = {"step": step, "tool": call.name, "args": call.arguments, "ok": result.ok, "error": result.error}
                log.append(entry)
                self._emit("loop.tool", step=step, tool=call.name, ok=result.ok, error=result.error, args_preview=self._preview(call.arguments))
                
                print(f"\ntool call: {call.name}({call.arguments}) -> {result}\n")

                if self._sessions is not None and sid is not None:
                    self._sessions.append(sid, {
                        "event": "tool", "step": step, "tool": call.name, "ok": result.ok, "error": result.error,
                    })
                    
                # Feed each tool result back to the model as a `tool` turn so
                # the next step reasons from observations, not from guesses.
                raw_mcp = result.meta.get("mcp") if isinstance(result.meta, dict) else None
                if raw_mcp is not None:
                    tool_content = self._json_text(raw_mcp)
                elif result.ok:
                    tool_content = self._json_text(result.data)
                else:
                    tool_content = f"ERROR: {result.error}"
                tool_msg = Message(
                    role="tool",
                    name=call.name,
                    tool_call_id=call.id,
                    content=tool_content,
                )
                history.append(tool_msg)
                if self._memory is not None:
                    self._memory.append(tool_msg)

            print(f"=== Step {step} ended ===\n\n")

        self._emit("loop.max_steps", steps=self._max, tools_called=len(log))

        if self._sessions is not None and sid is not None:
            self._sessions.append(sid, {
                "event": "done", "halted": "max_steps", "steps": self._max, "tool_log": log,
            })

        return LoopResult("", self._max, log, "max_steps", plan=plan_steps, session_id=sid)

    # ---------- helpers ----------

    def _pack(self, history: list[Message], system_prompt: str | None = None) -> list[Message]:

        sys_text = system_prompt if system_prompt is not None else self._system
        
        if self._budget is None:
            return [Message("system", sys_text), *history]
        
        mem_raw = self._memory.recent() if self._memory is not None else None
        # Cross-session memory is for *recall only*. Replaying past
        # `assistant` tool_use turns or `tool` results into a fresh
        # Anthropic request corrupts the protocol (the matching pair lives
        # in a different session). Filter memory to plain user/assistant
        # text turns and drop any with tool_calls.
        mem: list[Message] = []
        if mem_raw:
            for m in mem_raw:
                if m.role not in ("user", "assistant"):
                    continue
                if getattr(m, "tool_calls", None):
                    continue
                if not (isinstance(m.content, str) and m.content.strip()):
                    continue
                mem.append(m)

        # Avoid feeding the same in-loop messages back via memory replay.
        in_loop_ids = {id(m) for m in (history or [])}
        mem = [m for m in mem if id(m) not in in_loop_ids]
        packed = self._budget.pack(sys_text, history=history, memory=mem)

        # Anthropic requires messages[0].role == "user". Move recall ahead
        # of the system prompt? No — keep system first, then ensure the
        # *first non-system* turn is user. Reorder: system + (older
        # memory in chronological order) + (in-loop history). If the
        # leading non-system message is an assistant from memory, drop
        # leading assistants until we land on a user.
        # In short: keep the current loop context intact, prepend only safe
        # recalled history, and guarantee the first conversational turn is user.
        sys_msgs = [m for m in packed if m.role == "system"]
        in_loop  = [m for m in packed if id(m) in in_loop_ids]
        older    = [m for m in packed if m.role != "system" and id(m) not in in_loop_ids]

        while older and older[0].role != "user":
            older.pop(0)
        
        return sys_msgs + older + in_loop

    def _emit(self, event: str, **fields) -> None:
        if self._log_sink is not None:
            self._log_sink.log(event, **fields)

    @staticmethod
    def _preview(args: dict, limit: int = 120) -> dict:
        out: dict = {}
        for k, v in (args or {}).items():
            if isinstance(v, str):
                out[k] = v if len(v) <= limit else f"<str len={len(v)}> {v[:limit]}\u2026"
            else:
                s = repr(v)
                out[k] = s if len(s) <= limit else s[:limit] + f"\u2026(+{len(s) - limit})"
        return out

    @staticmethod
    def _json_text(value) -> str:
        if isinstance(value, str):
            return value
        try:
            return json.dumps(value, ensure_ascii=False)
        except TypeError:
            return str(value)
