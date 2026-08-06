"""Framework adapter: maps Microsoft Agent Framework's stream onto AgentEvent.

Interfaces (TUI, headless CLI, eval) depend only on `run_turn`; swapping the
framework means rewriting this file and `agents.py`, nothing else.

Streaming model: ``agent.run(msg, stream=True, session=...)`` yields
AgentResponseUpdate objects, each carrying a list of ``Content`` items. The
content's ``.type`` drives the mapping:

    "text"            -> token
    "text_reasoning"  -> reasoning
    "function_call"   -> tool_start  (call_id / name / arguments)
    "function_result" -> tool_end    (call_id / result / exception)
    "usage"           -> summed into the single usage event

The agent auto-executes tools between model turns, so function_call and
function_result contents arrive on the same stream.

The no-op ``think`` scratchpad tool (added by ``build_agent(think=True)``) is a
special case: instead of a 🛠 panel, a ``think`` function_call is deferred and
its function_result is emitted as a ``reasoning`` event carrying the ``thought``
argument, stamped with the step's duration (measured like a tool's). This gives
visible reasoning on standard chat models that emit no ``text_reasoning``.

**Fragility note:** streamed ``function_call`` arguments may arrive across
several updates. This adapter announces a tool the first time it sees a
``function_call`` for a given ``call_id`` (with whatever arguments are present
then) and pairs the later ``function_result`` on that id. If a future provider
streams partial arguments before the name, inspect raw content shape first.

Reasoning: real reasoning models emit ``text_reasoning`` contents. The fake
client never does, so in ``--fake`` mode the adapter injects one deterministic
``reasoning`` event before the answer (analogous to the fake final) to keep the
ThinkingPanel path exercised offline. ``think=False`` suppresses the trace
entirely (real or injected), so no 💭 panel is produced.

Usage: real mode sums ``usage`` contents (input/output/cache token counts);
fake mode reports zero for parity across scaffolds.

Memory: ``Agent`` is stateless — conversation context lives in the per-session
``AgentSession`` this module caches and threads through each ``run``.
"""

import json
import os
import time

from agent_framework import Agent, AgentSession, Content, Message

from .agents import build_agent, summarize_messages
from .events import AgentEvent, format_duration
from .memory import get_memory, inject
from .pricing import context_cap

AGENT_NAME = "assistant"

THINK_TOOL = "think"  # the scratchpad tool; its calls render as 💭 reasoning

# One (agent, session) per (session_id, fake, model, think): the AgentSession
# carries conversation context across successive run() calls; a model override
# or a thinking toggle rebuilds under a distinct key (the think tool is added or
# omitted at build time).
_sessions: dict[tuple[str, bool, str | None, bool], tuple[Agent, AgentSession]] = {}


#: The AgentSession carries the conversation, so it is cached per SESSION and
#: reused by every agent built for it. The agent is rebuilt to change model or
#: thinking; the conversation must survive that — pairing a fresh session with
#: each rebuild made `/model` and `/thinking` silently start an empty history
#: mid-conversation.
_conversations: dict[str, AgentSession] = {}


def _agent_for(session_id: str, fake: bool, model: str | None = None, think: bool = True):
    key = (session_id, fake, model, think)
    entry = _sessions.get(key)
    if entry is None:
        agent = build_agent(fake=fake, model=model, think=think)
        convo = _conversations.get(session_id)
        if convo is None:
            convo = _conversations[session_id] = agent.create_session(session_id=session_id)
        entry = _sessions[key] = (agent, convo)
    return entry


def reset_session(session_id: str, fake: bool = False) -> None:
    """Drop the cached agent *and* conversation so the next turn starts fresh."""
    for key in [k for k in _sessions if k[0] == session_id]:
        _sessions.pop(key, None)
    _conversations.pop(session_id, None)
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


def _session_messages(session: AgentSession) -> list | None:
    """The AgentSession's in-memory message list (default InMemoryHistoryProvider,
    source id ``in_memory``), or None if nothing has been stored yet."""
    store = (session.state or {}).get("in_memory") or {}
    msgs = store.get("messages")
    return msgs if isinstance(msgs, list) else None


#: What a synthesized result says. Phrased as a fact about the RUN rather than
#: about the tool, because the tool may well have worked — the turn just died
#: before its answer was recorded, and a model told "the tool failed" would
#: report a failure that never happened.
INTERRUPTED_TOOL_RESULT = (
    "No result was recorded — the previous turn ended before this tool call "
    "completed (cancelled, or the run failed). Call the tool again if you still "
    "need it; do not report its outcome from memory."
)


def _call_ids(message, kind: str) -> list[tuple[str, str]]:
    """``(call_id, name)`` for every ``function_call``/``function_result`` content
    on a message."""
    return [
        (c.call_id, getattr(c, "name", "") or "tool")
        for c in (getattr(message, "contents", None) or [])
        if getattr(c, "type", "") == kind and getattr(c, "call_id", "")
    ]


def repair_tool_call_pairs(messages: list) -> tuple[list, int, int]:
    """Make a message history satisfy "every tool call is answered, exactly once".

    Providers reject a conversation where a tool call has no result after it. The
    session's message list is appended to AS the run proceeds, so a turn that
    dies between the call and its result — cancelled from the UI, killed mid-run,
    or failed inside the tool — leaves exactly that shape behind, and then EVERY
    later turn is rejected before it starts: the session is bricked until it is
    cleared, which throws away the conversation to fix a bookkeeping artifact.

    So the history is repaired on the way in rather than trusted: an unanswered
    call gets a synthetic error result, and a result whose call is not in the
    history at all is dropped. Returns ``(messages, synthesized, dropped)``.
    """
    declared = {cid for m in messages for cid, _n in _call_ids(m, "function_call")}
    out: list = []
    pending: list[tuple[str, str]] = []
    synthesized = dropped = 0

    def flush() -> None:
        nonlocal synthesized
        for cid, _name in pending:
            out.append(Message("tool", [
                Content.from_function_result(cid, exception=INTERRUPTED_TOOL_RESULT)
            ]))
            synthesized += 1
        pending.clear()

    for msg in messages:
        results = _call_ids(msg, "function_result")
        if results:
            orphans = {cid for cid, _n in results if cid not in declared}
            if orphans:
                # Drop only the stranded content, not the whole message — it may
                # carry results that ARE paired, or text alongside them.
                kept = [c for c in msg.contents
                        if getattr(c, "call_id", "") not in orphans]
                dropped += len(msg.contents) - len(kept)
                if not kept:
                    continue
                msg = Message(msg.role, kept)
                results = _call_ids(msg, "function_result")
            answered = {cid for cid, _n in results}
            pending[:] = [p for p in pending if p[0] not in answered]
            out.append(msg)
            continue
        flush()  # any other message ends the run of results
        out.append(msg)
        pending.extend(_call_ids(msg, "function_call"))
    flush()
    return out, synthesized, dropped


def heal_session(session: AgentSession) -> int:
    """Repair a session's stored history in place. Returns how many calls it
    answered.

    Runs before every turn, so a session broken by a cancel or a crash recovers
    on the next message instead of erroring forever. A clean history is left
    untouched.
    """
    msgs = _session_messages(session)
    if not msgs:
        return 0
    fixed, synthesized, dropped = repair_tool_call_pairs(msgs)
    if not (synthesized or dropped):
        return 0
    msgs[:] = fixed  # rewrite the list in place, as compact_session does
    return synthesized


async def compact_session(
    session_id: str,
    fake: bool = False,
    model: str | None = None,
    think: bool = True,
    keep_last: int = COMPACT_KEEP_LAST,
) -> dict:
    """Summarize the older messages in this session and rewrite its stored history
    so the running context (and ctx%) shrinks, while recent turns stay verbatim
    and the conversation continues coherently.

    Reads the AgentSession's in-memory message list, summarizes all but the last
    ``keep_last`` messages (rounded forward to a user-message boundary so the kept
    tail never starts mid tool-call), and replaces the history with a single
    summary message followed by that tail. Returns ``{"removed", "kept",
    "summary"}``; ``removed == 0`` means there was too little history to compact
    (a no-op).

    Note: the summary permanently replaces the original messages — a summarizer
    that ingests untrusted tool output is an indirect prompt-injection surface."""
    entry = next((v for k, v in _sessions.items() if k[0] == session_id), None)
    if entry is None:
        return {"removed": 0, "kept": 0, "summary": ""}
    _agent, session = entry
    msgs = _session_messages(session)
    if not msgs or len(msgs) <= keep_last + 1:
        return {"removed": 0, "kept": len(msgs or []), "summary": ""}

    # Cut on a user-message boundary so the kept tail always begins a turn --
    # never a bare assistant/tool message that would dangle. Prefer the
    # boundary at or before the target (keeping a little more than keep_last);
    # scanning forward instead can run past the end, which would compact the
    # whole thread and drop the most recent turn entirely.
    target = len(msgs) - keep_last
    starts = [i for i, m in enumerate(msgs) if getattr(m, "role", None) == "user" and i > 0]
    cut = next((i for i in reversed(starts) if i <= target), None) or next(iter(starts), None)
    if cut is None:  # only one turn in the thread — nothing safe to cut
        return {"removed": 0, "kept": len(msgs), "summary": ""}
    head, tail = msgs[:cut], msgs[cut:]

    # Fake mode has no model to summarize with; stub the recap so /compact is
    # exercised offline (tests, --fake).
    if fake:
        summary = f"[compacted {len(head)} earlier message(s)]"
    else:
        summary = await summarize_messages(head, model=model)

    seed = Message(
        "user", [Content.from_text(f"Summary of the earlier conversation:\n{summary}")]
    )
    msgs[:] = [seed, *tail]  # rewrite the list in place (no public replace-all)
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
    """Pull the ``thought`` out of a think-tool call's arguments (a dict or a
    JSON string, depending on how the provider streams them)."""
    val = None
    if isinstance(arguments, dict):
        val = arguments.get("thought")
    elif isinstance(arguments, str):
        try:
            val = (json.loads(arguments) or {}).get("thought")
        except (ValueError, AttributeError):
            val = arguments
    if not isinstance(val, str):
        val = "" if val is None else str(val)
    return val.strip() or "(thinking)"


async def run_turn(
    user_msg: str,
    session_id: str,
    fake: bool = False,
    model: str | None = None,
    think: bool = True,
):
    """Run one agent turn; yield token/reasoning/tool_*/usage events, then one final/error."""
    agent, session = _agent_for(session_id, fake, model, think)
    # Long-term memory (opt-in via MEMORY_BACKEND): recall relevant facts and
    # inject them into the prompt; remember the exchange after the answer.
    mem = get_memory()
    recalled: list[str] = []
    parts: list[str] = []
    pending: dict[str, dict] = {}  # call_id -> {name, started, thought?}
    tokens_in = tokens_out = tokens_cache = 0
    last_call_in = 0  # input tokens of the most recent call = context size
    try:
        # The fake client never emits reasoning; inject one deterministic event
        # up front so the 💭 panel renders before the answer, as a real reasoning
        # model's thinking would.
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
        # The session's history is appended to as the run proceeds, so a turn that
        # died between a tool call and its result left a call with no result —
        # a shape providers reject, which would make the session answer nothing
        # until it was cleared. Heal it here instead, and say so rather than
        # editing the conversation behind the user's back.
        try:
            healed = heal_session(session)
        except Exception:  # noqa: BLE001 - a failed repair must not block the turn
            healed = 0
        if healed:
            yield AgentEvent(
                "status",
                f"recovered {healed} unfinished tool call(s) from an interrupted "
                "turn — their results are gone, so ask again if an answer below "
                "looks thin",
            )
        async for update in agent.run(inject(recalled, user_msg), stream=True, session=session):
            for content in update.contents or []:
                ctype = content.type
                if ctype == "text":
                    text = content.text or ""
                    if text:
                        parts.append(text)
                        yield AgentEvent("token", text)
                elif ctype == "text_reasoning":
                    if think and content.text:
                        yield AgentEvent("reasoning", content.text, agent=AGENT_NAME)
                elif ctype == "function_call":
                    cid = content.call_id or content.name or ""
                    if cid not in pending:
                        name = content.name or "tool"
                        entry = pending[cid] = {"name": name, "started": time.monotonic()}
                        if name == THINK_TOOL:
                            # Defer: the think call renders as a 💭 reasoning event
                            # (no 🛠 panel), emitted when its result returns and
                            # stamped with the step's duration (like a tool's).
                            entry["thought"] = _think_text(content.arguments)
                        else:
                            yield AgentEvent(
                                "tool_start",
                                f"{AGENT_NAME} · {name} …",
                                agent=AGENT_NAME,
                                tool=name,
                                detail=_arg_snippet(content.arguments),
                                call_id=cid,
                            )
                elif ctype == "function_result":
                    cid = content.call_id or ""
                    now = time.monotonic()
                    entry = pending.pop(cid, {"name": AGENT_NAME, "started": now})
                    name = entry["name"]
                    dt = now - entry["started"]
                    if name == THINK_TOOL:
                        if think:
                            yield AgentEvent(
                                "reasoning", entry.get("thought") or "(thinking)",
                                agent=AGENT_NAME, duration=dt,
                            )
                        continue
                    ok = content.exception is None
                    yield AgentEvent(
                        "tool_end",
                        f"{AGENT_NAME} · {name} {'✓' if ok else '✗'} ({format_duration(dt)})",
                        agent=AGENT_NAME,
                        tool=name,
                        detail=str(content.result if ok else content.exception)[:600],
                        duration=dt,
                        ok=ok,
                        call_id=cid,
                    )
                elif ctype == "usage" and not fake:
                    u = content.usage_details or {}
                    # Billing sums every call; the context is only what the last
                    # call carried (each step re-sends the conversation).
                    last_call_in = int(u.get("input_token_count", 0) or 0) or last_call_in
                    tokens_in += int(u.get("input_token_count", 0) or 0)
                    tokens_out += int(u.get("output_token_count", 0) or 0)
                    tokens_cache += int(u.get("cache_read_input_token_count", 0) or 0)
        if mem:
            mem.remember(user_msg, "".join(parts))  # persist the exchange for future turns
        # Context size for the next turn's auto-compact check: the last call's
        # input, not the billed sum over every call in the turn.
        _last_input[session_id] = last_call_in or tokens_in
        # Exactly one usage event per turn (all-zero in fake mode), before final.
        yield AgentEvent(
            "usage", "", tokens_in=tokens_in, tokens_out=tokens_out, tokens_cache=tokens_cache
        )
        yield AgentEvent("final", "".join(parts))
    except Exception as e:  # noqa: BLE001 — surface any framework failure as an event
        yield AgentEvent("error", str(e))
