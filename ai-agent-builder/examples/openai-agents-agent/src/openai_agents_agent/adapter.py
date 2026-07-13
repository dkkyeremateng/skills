"""Framework adapter: maps the OpenAI Agents SDK stream onto AgentEvent.

Interfaces (TUI, headless CLI, eval) depend only on `run_turn`; swapping the
framework means rewriting this file and `agents.py`, nothing else.

Streaming model: ``Runner.run_streamed(agent, input)`` returns a result whose
``stream_events()`` yields:

    RawResponsesStreamEvent  (data = ResponseTextDeltaEvent)  -> token
    RunItemStreamEvent name="tool_called"                     -> tool_start
    RunItemStreamEvent name="tool_output"                     -> tool_end
    RunItemStreamEvent name="reasoning_item_created"          -> reasoning

After the stream drains, the final answer is ``result.final_output`` and token
usage is ``result.context_wrapper.usage``.

Memory: the SDK Agent is stateless. We keep the running input list per session
(``result.to_input_list()`` after each turn) and feed it back on the next turn.

Reasoning: reasoning models surface reasoning items; the offline fake does not,
so in ``--fake`` mode we inject one deterministic ``reasoning`` event up front.
``think=False`` suppresses the trace (real or injected).

Usage: real mode reads ``context_wrapper.usage``; fake mode reports zero for
parity with the other scaffolds.
"""

import json
import os
import time

from agents import Agent, RawResponsesStreamEvent, Runner, RunItemStreamEvent
from openai.types.responses import ResponseTextDeltaEvent

from .agents import AGENT_NAME, build_agent, summarize_messages
from .events import AgentEvent, format_duration
from .memory import get_memory, inject
from .pricing import context_cap

THINK_TOOL = "think"  # the scratchpad tool; its calls render as 💭 reasoning

# One Agent + its running input list per (session_id, fake, model, think). A
# thinking toggle rebuilds so the next turn's toolset matches the setting.
_sessions: dict[tuple[str, bool, str | None, bool], Agent] = {}
_history: dict[tuple[str, bool, str | None, bool], list] = {}


def _agent_for(session_id: str, fake: bool, model: str | None = None, think: bool = True):
    key = (session_id, fake, model, think)
    if key not in _sessions:
        _sessions[key] = build_agent(fake=fake, model=model, think=think)
        _history[key] = []
    return key


def reset_session(session_id: str, fake: bool = False) -> None:
    """Drop the cached agent + history for a session so its conversation restarts."""
    for key in [k for k in _sessions if k[0] == session_id]:
        _sessions.pop(key, None)
        _history.pop(key, None)
    _last_input.pop(session_id, None)


# Auto-compaction (interface-agnostic): the last turn's input-token count per
# session, used to decide whether to compact *before* the next turn. This makes
# /compact's benefit available to every run_turn caller — headless services, the
# eval harness, bots, REPLs — not just the TUI command.
_last_input: dict[str, int] = {}


def _autocompact_fraction() -> float | None:
    """Fraction of the context window at which run_turn compacts before a turn,
    read from ``AGENT_AUTO_COMPACT`` (e.g. ``"0.85"``). Unset, non-numeric, or
    outside ``(0, 1]`` disables it — so default behavior is unchanged."""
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


def _is_user_item(item) -> bool:
    """True if a running-input item is a user message. Tolerant of the plain dicts
    we store and of any item objects to_input_list() may return."""
    if isinstance(item, dict):
        return item.get("role") == "user"
    return getattr(item, "role", None) == "user"


async def compact_session(
    session_id: str,
    fake: bool = False,
    model: str | None = None,
    think: bool = True,
    keep_last: int = COMPACT_KEEP_LAST,
) -> dict:
    """Summarize the older messages in this session and rewrite its stored input
    list so the running context (and ctx%) shrinks, while recent turns stay
    verbatim and the conversation continues coherently.

    Reads the session's running input list (the per-key history the adapter feeds
    back each turn), summarizes all but the last ``keep_last`` items (rounded
    forward to a user-message boundary so the kept tail never starts mid
    tool-call), and replaces the history with a single summary message followed by
    that tail. Returns ``{"removed", "kept", "summary"}``; ``removed == 0`` means
    there was too little history to be worth compacting (a no-op)."""
    key = (session_id, fake, model, think)
    items = _history.get(key)
    if not items or len(items) <= keep_last + 1:
        return {"removed": 0, "kept": len(items or []), "summary": ""}

    # Cut at or after the target so the kept tail begins on a user message (or is
    # empty) — never a bare tool/assistant item that would dangle without context.
    cut = len(items) - keep_last
    while cut < len(items) and not _is_user_item(items[cut]):
        cut += 1
    head, tail = items[:cut], items[cut:]
    if not head:
        return {"removed": 0, "kept": len(items), "summary": ""}

    # Fake mode has no model to summarize with (the fake model returns a canned
    # reply); stub the recap so /compact is exercised offline (tests, --fake).
    if fake:
        summary = f"[compacted {len(head)} earlier message(s)]"
    else:
        summary = await summarize_messages(head, model=model)

    seed = {"role": "user", "content": f"Summary of the earlier conversation:\n{summary}"}
    _history[key] = [seed, *tail]
    return {"removed": len(head), "kept": len(tail) + 1, "summary": summary}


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


def _think_text(arguments) -> str:
    """Pull the ``thought`` out of a think-tool call's arguments (a JSON string,
    or already a dict), falling back to the raw text."""
    if isinstance(arguments, dict):
        return str(arguments.get("thought", "")).strip() or "(thinking)"
    try:
        return (json.loads(arguments) or {}).get("thought", "").strip() or "(thinking)"
    except (ValueError, TypeError, AttributeError):
        return (str(arguments) if arguments else "").strip() or "(thinking)"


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
    recalled = mem.recall(user_msg) if mem else []
    parts: list[str] = []
    # call_id -> (tool name, start time, think thought or None)
    pending: dict[str, tuple[str, float, str | None]] = {}
    tokens_in = tokens_out = tokens_cache = 0
    try:
        if fake and think:
            yield AgentEvent(
                "reasoning", "Assessing the request before answering.", agent=AGENT_NAME
            )
        if recalled:
            yield AgentEvent("status", f"recalled {len(recalled)} memory item(s)")
        # Auto-compaction: if the previous turn's input reached the configured
        # fraction of the context window, compact before running this turn so the
        # context stays bounded. Works for any interface (headless, eval, service),
        # not just the TUI's /compact command. This rewrites _history[key], so it
        # runs before input_items is built from that history below.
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
        input_items = _history[key] + [{"role": "user", "content": inject(recalled, user_msg)}]
        result = Runner.run_streamed(agent, input_items)
        async for ev in result.stream_events():
            if isinstance(ev, RawResponsesStreamEvent):
                if isinstance(ev.data, ResponseTextDeltaEvent) and ev.data.delta:
                    parts.append(ev.data.delta)
                    yield AgentEvent("token", ev.data.delta)
            elif isinstance(ev, RunItemStreamEvent):
                if ev.name == "tool_called":
                    raw = ev.item.raw_item  # ResponseFunctionToolCall
                    name = str(getattr(raw, "name", "tool") or "tool")
                    cid = str(getattr(raw, "call_id", "") or name)
                    arguments = getattr(raw, "arguments", None)
                    if name == THINK_TOOL:
                        # Defer: the think call's reasoning event is emitted when
                        # its result returns, stamped with the step's duration
                        # (measured like a tool's). No 🛠 panel.
                        pending[cid] = (name, time.monotonic(), _think_text(arguments))
                        continue
                    pending[cid] = (name, time.monotonic(), None)
                    yield AgentEvent(
                        "tool_start",
                        f"{AGENT_NAME} · {name} …",
                        agent=AGENT_NAME,
                        tool=name,
                        detail=_arg_snippet(arguments),
                        call_id=cid,
                    )
                elif ev.name == "tool_output":
                    raw = ev.item.raw_item  # dict: {"call_id", "output", ...}
                    cid = str(raw.get("call_id", "")) if isinstance(raw, dict) else ""
                    name, started, thought = pending.pop(
                        cid, (AGENT_NAME, time.monotonic(), None)
                    )
                    dt = time.monotonic() - started
                    if name == THINK_TOOL:
                        # A think call ends a reasoning step: emit the thought now
                        # (no 🛠 panel), stamped with how long the step took.
                        if think and thought:
                            yield AgentEvent(
                                "reasoning", thought, agent=AGENT_NAME, duration=dt
                            )
                        continue
                    yield AgentEvent(
                        "tool_end",
                        f"{AGENT_NAME} · {name} ✓ ({format_duration(dt)})",
                        agent=AGENT_NAME,
                        tool=name,
                        detail=str(getattr(ev.item, "output", ""))[:600],
                        duration=dt,
                        ok=True,
                        call_id=cid,
                    )
                elif ev.name == "reasoning_item_created" and think:
                    text = str(getattr(ev.item, "raw_item", "") or "")
                    if text:
                        yield AgentEvent("reasoning", text[:2000], agent=AGENT_NAME)
        _history[key] = result.to_input_list()  # persist conversation for the next turn
        if not fake:
            u = result.context_wrapper.usage
            tokens_in = int(u.input_tokens or 0)
            tokens_out = int(u.output_tokens or 0)
            tokens_cache = int(getattr(u.input_tokens_details, "cached_tokens", 0) or 0)
        # Remember this turn's input size so the next turn can decide whether to
        # auto-compact (see the pre-turn check above).
        _last_input[session_id] = tokens_in
        answer = "".join(parts) or str(result.final_output or "")
        if mem:
            mem.remember(user_msg, answer)  # persist the exchange
        # Exactly one usage event per turn (all-zero in fake mode), before final.
        yield AgentEvent(
            "usage", "", tokens_in=tokens_in, tokens_out=tokens_out, tokens_cache=tokens_cache
        )
        yield AgentEvent("final", answer)
    except Exception as e:  # noqa: BLE001 — surface any framework failure as an event
        yield AgentEvent("error", str(e))
