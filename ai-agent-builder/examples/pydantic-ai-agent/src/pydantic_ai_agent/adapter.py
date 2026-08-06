"""Framework adapter: maps Pydantic AI's event stream onto AgentEvent.

Interfaces (TUI, headless CLI, eval) depend only on `run_turn`; swapping the
framework means rewriting this file and `agents.py`, nothing else.

Streaming model: ``agent.run_stream_events(msg, message_history=...)`` yields a
flat stream of typed events. We map them by class name:

    PartDeltaEvent / TextPartDelta       -> token          (streamed answer text)
    PartDeltaEvent / ThinkingPartDelta   -> reasoning       (reasoning models)
    PartStartEvent / ThinkingPart        -> reasoning       (initial thought chunk)
    FunctionToolCallEvent                -> tool_start      (name / args / call_id)
    FunctionToolResultEvent              -> tool_end        (result / error)
    AgentRunResultEvent                  -> final answer + usage; save history

Pydantic AI runs the tool-call loop internally, so tool-call and tool-result
events arrive on the same stream between the model turns.

Memory: the `Agent` is stateless; conversation context is the message list from
the previous run's ``result.all_messages()``, cached per session and passed back
as ``message_history`` on the next turn.

Reasoning: real reasoning models emit ThinkingPart deltas. TestModel does not,
so in ``--fake`` mode we inject one deterministic ``reasoning`` event up front to
keep the ThinkingPanel path exercised offline. ``think=False`` suppresses the
trace (real or injected), so no 💭 panel is produced.

think tool: standard chat models emit no ThinkingPart, so ``build_agent`` gives
them a no-op ``think(thought)`` scratchpad tool when ``think=True``. A ``think``
tool call is routed to a ``reasoning`` event (its ``thought`` arg is the text),
stamped with the step's duration and suppressing its 🛠 panel, so any model can
surface visible reasoning.

Usage: real mode reads ``result.usage`` (input/output/cache-read tokens); fake
mode reports zero for parity with the other scaffolds.
"""

import json
import os
import time

from pydantic_ai import (
    Agent,
    AgentRunResultEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    PartDeltaEvent,
    PartStartEvent,
    RetryPromptPart,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
)

from pydantic_ai.messages import ModelRequest, UserPromptPart

from .agents import AGENT_NAME, build_agent, summarize_messages
from .events import AgentEvent, format_duration
from .memory import get_memory, inject
from .pricing import context_cap

# One Agent + its message history per (session_id, fake, model, think). A model
# override or a thinking toggle rebuilds under a distinct key (so the next turn
# uses the new setting); the history list carries the conversation.
_sessions: dict[tuple[str, bool, str | None, bool], Agent] = {}
#: Conversation per SESSION, not per (session, fake, model, think): the agent
#: is rebuilt to change model or thinking, but the conversation must survive
#: that — keying it off those settings made `/model` and `/thinking` silently
#: start an empty history mid-conversation.
_history: dict[str, list] = {}


def _agent_for(session_id: str, fake: bool, model: str | None = None, think: bool = True):
    key = (session_id, fake, model, think)
    if key not in _sessions:
        _sessions[key] = build_agent(fake=fake, model=model, think=think)
        _history.setdefault(session_id, [])
    return key


def reset_session(session_id: str, fake: bool = False) -> None:
    """Drop the cached agent + history for a session so its conversation restarts."""
    for key in [k for k in _sessions if k[0] == session_id]:
        _sessions.pop(key, None)
        _history.pop(key[0], None)
    _last_input.pop(session_id, None)


# Auto-compaction (interface-agnostic): the last turn's input-token count per
# session, used to decide whether to compact *before* the next turn.
_last_input: dict[str, int] = {}


def _autocompact_fraction() -> float | None:
    """Fraction of the context window at which run_turn compacts before a turn,
    from AGENT_AUTO_COMPACT (e.g. "0.85"). Unset / non-numeric / outside (0,1]
    disables it — default behavior unchanged."""
    raw = os.environ.get("AGENT_AUTO_COMPACT")
    if not raw:
        return None
    try:
        frac = float(raw)
    except ValueError:
        return None
    return frac if 0 < frac <= 1 else None


def _resolved_model(model: str | None) -> str:
    return model or os.environ.get("OPENAI_MODEL") or "gpt-4.1-mini"


COMPACT_KEEP_LAST = 4  # recent messages left verbatim after the summary seed


async def compact_session(
    session_id: str,
    fake: bool = False,
    model: str | None = None,
    think: bool = True,
    keep_last: int = COMPACT_KEEP_LAST,
) -> dict:
    """Summarize older messages in this session and rewrite its stored history so
    the running context (and ctx%) shrinks, while recent turns stay verbatim.
    Returns ``{"removed","kept","summary"}``; ``removed == 0`` means there was too
    little history to be worth compacting (a no-op)."""
    key = (session_id, fake, model, think)
    msgs = _history.get(key[0])
    if not msgs or len(msgs) <= keep_last + 1:
        return {"removed": 0, "kept": len(msgs or []), "summary": ""}
    # Cut on a user-turn boundary so the kept tail starts on a user message,
    # never a bare assistant/tool response. Prefer the boundary at or before
    # the target (keeping a little more than keep_last); scanning forward
    # instead can run past the end, which would compact the whole history and
    # drop the most recent turn entirely.
    def _is_user_turn(m) -> bool:
        return type(m).__name__ == "ModelRequest" and any(
            isinstance(p, UserPromptPart) for p in getattr(m, "parts", [])
        )

    target = len(msgs) - keep_last
    starts = [i for i, m in enumerate(msgs) if _is_user_turn(m) and i > 0]
    cut = next((i for i in reversed(starts) if i <= target), None) or next(iter(starts), None)
    if cut is None:  # only one turn in the history — nothing safe to cut
        return {"removed": 0, "kept": len(msgs), "summary": ""}
    head, tail = msgs[:cut], msgs[cut:]
    if fake:
        summary = f"[compacted {len(head)} earlier message(s)]"
    else:
        summary = await summarize_messages(head, model=model)
    _history[key[0]] = [
        ModelRequest(
            parts=[UserPromptPart(content=f"Summary of the earlier conversation:\n{summary}")]
        ),
        *tail,
    ]
    return {"removed": len(head), "kept": len(tail) + 1, "summary": summary}


THINK_TOOL = "think"  # the scratchpad tool; its calls render as 💭 reasoning


def _think_text(args) -> str:
    """Pull the ``thought`` out of a think-tool call's args (dict or JSON str)."""
    if isinstance(args, dict):
        return (args.get("thought") or "").strip() or "(thinking)"
    try:
        return (json.loads(args) or {}).get("thought", "").strip() or "(thinking)"
    except (ValueError, AttributeError, TypeError):
        return (str(args) if args else "").strip() or "(thinking)"


def _arg_snippet(arguments) -> str:
    """A short, display-safe rendering of a tool call's arguments."""
    if arguments is None:
        return ""
    if isinstance(arguments, str):
        return arguments[:400]
    try:
        return json.dumps(arguments, ensure_ascii=False, default=str)[:400]
    except (TypeError, ValueError):
        return str(arguments)[:400]


async def run_turn(
    user_msg: str,
    session_id: str,
    fake: bool = False,
    model: str | None = None,
    think: bool = True,
):
    """Run one agent turn; yield token/reasoning/tool_*/usage events, then one final/error."""
    key = _agent_for(session_id, fake, model, think)
    agent = _sessions[key]
    mem = get_memory()
    recalled: list[str] = []
    parts: list[str] = []
    # call_id -> {name, started, is_think, args}. The think tool is deferred: its
    # reasoning event is emitted when its result returns (stamped with duration).
    pending: dict[str, dict] = {}
    tokens_in = tokens_out = tokens_cache = 0
    try:
        if fake and think:
            yield AgentEvent(
                "reasoning", "Assessing the request before answering.", agent=AGENT_NAME
            )
        # Inside the try: a corrupt memory store must surface as an error event
        # like any other failure, never raise out of the generator.
        recalled = mem.recall(user_msg) if mem else []
        if recalled:
            yield AgentEvent("status", f"recalled {len(recalled)} memory item(s)")
        frac = _autocompact_fraction()
        if frac is not None:
            prev = _last_input.get(session_id, 0)
            cap = context_cap(_resolved_model(model))
            if prev and prev >= cap * frac:
                res = await compact_session(session_id, fake=fake, model=model, think=think)
                if res.get("removed"):
                    _last_input[session_id] = 0
                    yield AgentEvent(
                        "status",
                        f"auto-compacted {res['removed']} older message(s) — context "
                        f"was ~{round(prev / cap * 100)}% of the window",
                    )
        async with agent.run_stream_events(
            inject(recalled, user_msg), message_history=_history[key[0]] or None
        ) as stream:
            async for ev in stream:
                if isinstance(ev, PartDeltaEvent):
                    if isinstance(ev.delta, TextPartDelta):
                        text = ev.delta.content_delta or ""
                        if text:
                            parts.append(text)
                            yield AgentEvent("token", text)
                    elif isinstance(ev.delta, ThinkingPartDelta) and think:
                        rc = ev.delta.content_delta or ""
                        if rc:
                            yield AgentEvent("reasoning", rc, agent=AGENT_NAME)
                elif isinstance(ev, PartStartEvent):
                    part = ev.part
                    if isinstance(part, TextPart) and part.content:
                        parts.append(part.content)
                        yield AgentEvent("token", part.content)
                    elif isinstance(part, ThinkingPart) and think and part.content:
                        yield AgentEvent("reasoning", part.content, agent=AGENT_NAME)
                elif isinstance(ev, FunctionToolCallEvent):
                    call = ev.part
                    cid = call.tool_call_id or call.tool_name
                    is_think = call.tool_name == THINK_TOOL
                    pending[cid] = {
                        "name": call.tool_name,
                        "started": time.monotonic(),
                        "is_think": is_think,
                        "args": call.args,
                    }
                    if is_think:
                        # Defer: the think call's reasoning event is emitted when
                        # its result returns (no 🛠 panel). Suppress the start.
                        continue
                    yield AgentEvent(
                        "tool_start",
                        f"{AGENT_NAME} · {call.tool_name} …",
                        agent=AGENT_NAME,
                        tool=call.tool_name,
                        detail=_arg_snippet(call.args),
                        call_id=cid,
                    )
                elif isinstance(ev, FunctionToolResultEvent):
                    res_part = ev.part
                    cid = res_part.tool_call_id or ""
                    entry = pending.pop(
                        cid, {"name": AGENT_NAME, "started": time.monotonic(), "is_think": False, "args": None}
                    )
                    dt = time.monotonic() - entry["started"]
                    if entry["is_think"]:
                        # The think tool's result ends a reasoning step: emit the
                        # thought now (no 🛠 panel), stamped with the step duration.
                        if think:
                            yield AgentEvent(
                                "reasoning", _think_text(entry["args"]),
                                agent=AGENT_NAME, duration=dt,
                            )
                        continue
                    # A retry (validation failure) surfaces as a RetryPromptPart.
                    ok = not isinstance(res_part, RetryPromptPart)
                    payload = getattr(res_part, "content", res_part)
                    yield AgentEvent(
                        "tool_end",
                        f"{AGENT_NAME} · {entry['name']} {'✓' if ok else '✗'} ({format_duration(dt)})",
                        agent=AGENT_NAME,
                        tool=entry["name"],
                        detail=str(payload)[:600],
                        duration=dt,
                        ok=ok,
                        call_id=cid,
                    )
                elif isinstance(ev, AgentRunResultEvent):
                    result = ev.result
                    # Committed only from a COMPLETED run, and that is what keeps a
                    # cancelled or failed turn from stranding a tool call with no result —
                    # a shape every provider rejects, which would make every later turn
                    # fail on the way in. A history appended to as the run proceeds needs an
                    # explicit repair pass instead (see the LangGraph scaffolds).
                    _history[key[0]] = result.all_messages()
                    if not parts and result.output is not None:
                        # No streamed text deltas (rare): fall back to the final output.
                        parts.append(str(result.output))
                    if not fake:
                        u = result.usage
                        tokens_in = int(u.input_tokens or 0)
                        tokens_out = int(u.output_tokens or 0)
                        tokens_cache = int(u.cache_read_tokens or 0)
                    # Record the context size so the *next* turn can decide
                    # whether to auto-compact (see _autocompact_fraction).
                    # ``result.usage`` is the run total — a tool-using turn
                    # re-sends the whole conversation on every step, so only the
                    # last response's input reflects the live context.
                    responses = [
                        m for m in result.all_messages()
                        if type(m).__name__ == "ModelResponse"
                    ]
                    last_u = getattr(responses[-1], "usage", None) if responses else None
                    _last_input[session_id] = (
                        int(getattr(last_u, "input_tokens", 0) or 0) or tokens_in
                    )
        if mem:
            mem.remember(user_msg, "".join(parts))  # persist the exchange
        # Exactly one usage event per turn (all-zero in fake mode), before final.
        yield AgentEvent(
            "usage", "", tokens_in=tokens_in, tokens_out=tokens_out, tokens_cache=tokens_cache
        )
        yield AgentEvent("final", "".join(parts))
    except Exception as e:  # noqa: BLE001 — surface any framework failure as an event
        yield AgentEvent("error", str(e))
