"""Framework adapter: bridges the compiled graph to the AgentEvent stream.

Interfaces (TUI, headless CLI, eval harness) depend only on ``run_turn``;
swapping agent frameworks means reimplementing this module and nothing else.

Tool-call events (real mode): ``astream(stream_mode="messages")`` yields
every message produced inside the graph. Tool calls announced on streamed
``AIMessageChunk.tool_call_chunks`` (or complete ``AIMessage.tool_calls``
from non-streaming nodes) become ``tool_start`` events; the ``ToolMessage``
the tool node produces on completion becomes the paired ``tool_end`` with
wall-clock duration and a result snippet. The fake graph has no tools, so
fake runs emit no tool events.

Reasoning events: any streamed chunk carrying
``additional_kwargs["reasoning_content"]`` becomes a ``reasoning`` event
(``text`` = the thought, ``agent`` = AGENT_NAME). One code path serves both
modes — the fake graph attaches a deterministic ``reasoning_content`` to its
answer (so the 💭 panel is exercised offline), and a real reasoning model's
``reasoning_content`` deltas surface the same way.
"""

import contextlib
import itertools
import json
import os
import time
from typing import Any

from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage

try:  # aggregates token usage across the model invocation(s) in the turn
    from langchain_core.callbacks import get_usage_metadata_callback
except Exception:  # pragma: no cover - older langchain-core
    get_usage_metadata_callback = None

from langgraph.checkpoint.memory import MemorySaver

from .events import AgentEvent, format_duration
from .graph import build_graph, summarize_messages
from .memory import get_memory, inject
from .pricing import context_cap

AGENT_NAME = "Agent"  # single-agent scaffold: one name, depth stays 0

# One compiled graph per (session_id, fake, model, think) key — a model override
# or a thinking toggle rebuilds so its next turn uses the new setting. The
# conversation itself lives in the session's shared checkpointer below, not here.
_graphs: dict[tuple[str, bool, str | None, bool], Any] = {}

_call_ids = itertools.count(1)  # fallback ids when the provider omits them


#: One checkpointer per session, shared by every graph built for it. The graph
#: itself must be rebuilt to change model or thinking, but the conversation must
#: not: keying the history off those settings too made `/model` and `/thinking`
#: silently start an empty thread mid-conversation (and switching back resurrect
#: the abandoned one).
_checkpointers: dict[str, Any] = {}


def _checkpointer_for(session_id: str):
    saver = _checkpointers.get(session_id)
    if saver is None:
        saver = _checkpointers[session_id] = MemorySaver()
    return saver


def _graph_for(session_id: str, fake: bool, model: str | None = None, think: bool = True):
    key = (session_id, fake, model, think)
    if key not in _graphs:
        _graphs[key] = build_graph(
            fake=fake, model=model, think=think,
            checkpointer=_checkpointer_for(session_id),
        )
    return _graphs[key]


def reset_session(session_id: str) -> None:
    """Drop the cached graphs *and* the conversation for ``session_id`` so its
    next turn starts fresh. ``/new`` calls this."""
    for key in [k for k in _graphs if k[0] == session_id]:
        _graphs.pop(key, None)
    _checkpointers.pop(session_id, None)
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


#: What a synthesized result says. Phrased as a fact about the RUN rather than
#: about the tool, because the tool may well have worked — the turn just died
#: before its answer was recorded, and a model told "the tool failed" would
#: report a failure that never happened.
INTERRUPTED_TOOL_RESULT = (
    "No result was recorded — the previous turn ended before this tool call "
    "completed (cancelled, or the run failed). Call the tool again if you still "
    "need it; do not report its outcome from memory."
)


def _tool_call_ids(message: Any) -> list[tuple[str, str]]:
    """``(id, name)`` for every tool call an AI message will serialize.

    Includes ``invalid_tool_calls`` — a call whose arguments failed to parse is
    still sent to the provider as a tool-call block, so it still needs a result
    to pair with.
    """
    out: list[tuple[str, str]] = []
    for group in ("tool_calls", "invalid_tool_calls"):
        for call in getattr(message, group, None) or []:
            cid = call.get("id") if isinstance(call, dict) else getattr(call, "id", "")
            name = call.get("name") if isinstance(call, dict) else getattr(call, "name", "")
            if cid:
                out.append((cid, name or "tool"))
    return out


def repair_tool_call_pairs(messages: list) -> tuple[list, int, int]:
    """Make a message history satisfy "every tool call is answered, exactly once".

    Providers reject a conversation where a tool call has no result in the next
    message. A turn that dies between the model node and the tool node —
    cancelled from the UI, killed mid-run, or failed inside the tool node —
    checkpoints exactly that shape, and then EVERY later turn on the thread is
    rejected before it starts: the session is bricked until it is cleared, which
    throws away the conversation to fix a bookkeeping artifact.

    So the history is repaired on the way in rather than trusted: an unanswered
    call gets a synthetic error result, and a result whose call is not in the
    history at all is dropped. Returns ``(messages, synthesized, dropped)``.
    """
    declared = {cid for m in messages for cid, _n in _tool_call_ids(m)}
    out: list = []
    pending: list[tuple[str, str]] = []
    synthesized = dropped = 0

    def flush() -> None:
        nonlocal synthesized
        for cid, name in pending:
            out.append(ToolMessage(
                content=INTERRUPTED_TOOL_RESULT,
                tool_call_id=cid,
                name=name,
                status="error",
            ))
            synthesized += 1
        pending.clear()

    for msg in messages:
        if isinstance(msg, ToolMessage):
            if msg.tool_call_id not in declared:
                dropped += 1  # a result for a call no longer in the history
                continue
            # Results arrive as a run directly after their AI message, so this
            # only clears what that message is still waiting on.
            pending[:] = [p for p in pending if p[0] != msg.tool_call_id]
            out.append(msg)
            continue
        flush()  # any other message ends the run of results
        out.append(msg)
        pending.extend(_tool_call_ids(msg))
    flush()
    return out, synthesized, dropped


async def heal_thread(graph: Any, config: dict, as_node: str) -> int:
    """Repair a thread's checkpoint in place. Returns how many calls it answered.

    Runs before every turn, so a thread broken by a cancel or a crash recovers on
    the next message instead of erroring forever. A clean thread costs one state
    read and is left untouched.
    """
    from langchain_core.messages import RemoveMessage
    from langgraph.graph.message import REMOVE_ALL_MESSAGES

    state = await graph.aget_state(config)
    messages = list(state.values.get("messages", []) or [])
    if not messages:
        return 0
    fixed, synthesized, dropped = repair_tool_call_pairs(messages)
    if not (synthesized or dropped):
        return 0
    await graph.aupdate_state(
        config,
        {"messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), *fixed]},
        as_node=as_node,
    )
    return synthesized


COMPACT_KEEP_LAST = 4  # recent messages left verbatim after the summary seed


async def compact_session(
    session_id: str,
    fake: bool = False,
    model: str | None = None,
    think: bool = True,
    keep_last: int = COMPACT_KEEP_LAST,
) -> dict:
    """Summarize the older messages in this thread and rewrite its checkpoint so
    the running context (and ctx%) shrinks, while recent turns stay verbatim and
    the conversation continues coherently.

    Reads the thread's message history from the graph's checkpointer, summarizes
    all but the last ``keep_last`` messages (rounded forward to a user-message
    boundary so the kept tail never starts mid tool-call), and replaces the
    history with a single summary message followed by that tail. Returns
    ``{"removed", "kept", "summary"}``; ``removed == 0`` means there was too
    little history to be worth compacting (a no-op)."""
    from langchain_core.messages import HumanMessage, RemoveMessage
    from langgraph.graph.message import REMOVE_ALL_MESSAGES

    config = {"configurable": {"thread_id": session_id}}
    graph = _graph_for(session_id, fake, model, think)
    as_node = "respond" if fake else "model"  # the node that writes to `messages`

    state = await graph.aget_state(config)
    messages = list(state.values.get("messages", []))
    if len(messages) <= keep_last + 1:
        return {"removed": 0, "kept": len(messages), "summary": ""}

    # Cut on a user-message boundary so the kept tail always begins a turn --
    # never a bare ToolMessage dangling without its AI tool-call. Prefer the
    # boundary at or before the target (keeping a little more than keep_last);
    # scanning forward instead can run past the end, which would compact the
    # whole thread and drop the most recent turn entirely.
    target = len(messages) - keep_last
    starts = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage) and i > 0]
    cut = next((i for i in reversed(starts) if i <= target), None) or next(iter(starts), None)
    if cut is None:  # only one turn in the thread — nothing safe to cut
        return {"removed": 0, "kept": len(messages), "summary": ""}
    head, tail = messages[:cut], messages[cut:]

    # Fake mode has no model to summarize with; stub the recap so /compact is
    # exercised offline (tests, --fake).
    if fake:
        summary = f"[compacted {len(head)} earlier message(s)]"
    else:
        summary = await summarize_messages(head, model=model)

    seed = HumanMessage(content=f"Summary of the earlier conversation:\n{summary}")
    await graph.aupdate_state(
        config,
        {"messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), seed, *tail]},
        as_node=as_node,
    )
    return {"removed": len(head), "kept": len(tail) + 1, "summary": summary}


def _sum_usage(usage_metadata) -> tuple[int, int, int]:
    """Sum input/output/cache-read tokens across every model in a usage dict."""
    tin = tout = tcache = 0
    for v in (usage_metadata or {}).values():
        tin += int(v.get("input_tokens", 0) or 0)
        tout += int(v.get("output_tokens", 0) or 0)
        details = v.get("input_token_details") or {}
        tcache += int(details.get("cache_read", 0) or 0)
    return tin, tout, tcache


def _usage_delta(usage_metadata) -> tuple[int, int, int]:
    """Tokens from a single message's flat ``usage_metadata`` (one model call),
    as opposed to ``_sum_usage`` which reads the callback's by-model aggregate.
    Used to emit a live ``usage`` event as each model call in a turn completes."""
    um = usage_metadata or {}
    tin = int(um.get("input_tokens", 0) or 0)
    tout = int(um.get("output_tokens", 0) or 0)
    tcache = int((um.get("input_token_details") or {}).get("cache_read", 0) or 0)
    return tin, tout, tcache


def _chunk_text(chunk) -> str:
    content = chunk.content
    if isinstance(content, str):
        return content
    # Content-block format: a list of dicts carrying "text" entries.
    return "".join(
        block.get("text", "") for block in content if isinstance(block, dict)
    )


def _snippet(value, limit: int) -> str:
    if not isinstance(value, str):
        try:
            value = json.dumps(value, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            value = str(value)
    return value if len(value) <= limit else value[: limit - 1] + "…"


def _args_complete(args: str) -> bool:
    """True once an incrementally streamed args string is whole JSON."""
    if not args:
        return False
    try:
        json.loads(args)
    except ValueError:
        return False
    return True


def _tool_start(cid: str, entry: dict) -> AgentEvent:
    entry["announced"] = True
    return AgentEvent(
        "tool_start",
        f"{AGENT_NAME} · {entry['name']} …",
        agent=AGENT_NAME,
        tool=entry["name"],
        detail=_snippet(entry["args"], 400),
        call_id=cid,
    )


def _tool_end(cid: str, entry: dict, msg: ToolMessage) -> AgentEvent:
    ok = getattr(msg, "status", "success") != "error"
    dt = time.monotonic() - entry["started"]
    return AgentEvent(
        "tool_end",
        f"{AGENT_NAME} · {entry['name']} {'✓' if ok else '✗'} ({format_duration(dt)})",
        agent=AGENT_NAME,
        tool=entry["name"],
        detail=_snippet(msg.content, 600),
        duration=dt,
        ok=ok,
        call_id=cid,
    )


THINK_TOOL = "think"  # the scratchpad tool; its calls render as 💭 reasoning


def _think_text(args: str) -> str:
    """Pull the ``thought`` out of a think-tool call's args JSON."""
    try:
        return (json.loads(args) or {}).get("thought", "").strip() or "(thinking)"
    except (ValueError, AttributeError):
        return (args or "").strip() or "(thinking)"


def _announce(cid: str, entry: dict) -> AgentEvent | None:
    """The event to emit when a tool call is first seen: a ``tool_start`` for a
    real tool. For the think tool, return ``None`` and defer — its ``reasoning``
    event is emitted when the call's result returns, stamped with the step's
    duration (measured the same way a tool's duration is)."""
    if entry["name"] == THINK_TOOL:
        entry["announced"] = True
        entry["is_think"] = True
        return None
    return _tool_start(cid, entry)


async def _stream_events(graph, inputs, config):
    """Translate ``stream_mode="messages"`` output into AgentEvents.

    Yields "reasoning" for streamed model thinking, "token" for streamed
    answer text, plus paired "tool_start"/"tool_end" for every tool call.

    **Fragility note:** The tool-call chunk pairing below relies on
    ``AIMessageChunk.tool_call_chunks`` matching LangGraph's streaming
    format. If a future provider adapter emits complete tool calls in a
    single chunk (instead of incrementally), the ``by_index`` / ``calls``
    pairing may break. Inspect raw chunk shape first when debugging
    orphaned tool_start or mismatched tool names.
    """
    calls: dict[str, dict] = {}   # call_id -> {name, args, started, announced}
    by_index: dict[int, str] = {}  # streaming chunk index -> call_id

    def register(cid: str | None, name: str, args: str) -> tuple[str, dict]:
        cid = cid or f"call_{next(_call_ids)}"
        entry = calls.get(cid)
        if entry is None:
            entry = {
                "name": name,
                "args": args,
                "started": time.monotonic(),
                "announced": False,
            }
            calls[cid] = entry
        return cid, entry

    async for chunk, _meta in graph.astream(
        inputs, config, stream_mode="messages"
    ):
        # Any message type may carry the model's chain-of-thought in
        # additional_kwargs["reasoning_content"] (reasoning models put it
        # there; the fake graph mirrors that). Surface it before tool/token
        # handling so the 💭 panel can render alongside the answer.
        rc = (getattr(chunk, "additional_kwargs", None) or {}).get("reasoning_content")
        if rc:
            yield AgentEvent("reasoning", rc, agent=AGENT_NAME)
        # Live token usage: a model call reports its usage on its final chunk, so
        # emit a per-call delta as each completes (ReAct turns have several). The
        # counts tick up mid-run instead of jumping at the end; run_turn reconciles
        # any provider that doesn't stream per-call usage.
        din, dout, dcache = _usage_delta(getattr(chunk, "usage_metadata", None))
        if din or dout or dcache:
            yield AgentEvent("usage", "", tokens_in=din, tokens_out=dout, tokens_cache=dcache)
        if isinstance(chunk, ToolMessage):
            cid, entry = register(chunk.tool_call_id, chunk.name or "tool", "")
            if entry["name"] == THINK_TOOL:
                # The think tool's result ends a reasoning step: emit the thought
                # now (no 🛠 panel), stamped with how long the step took.
                entry["is_think"] = True
                dt = time.monotonic() - entry["started"]
                yield AgentEvent(
                    "reasoning", _think_text(entry["args"]),
                    agent=AGENT_NAME, duration=dt,
                )
            else:
                if not entry["announced"]:
                    # Args never became parseable: announce late so start/end pair.
                    yield _tool_start(cid, entry)
                yield _tool_end(cid, entry, chunk)
        elif isinstance(chunk, AIMessageChunk):
            for tc in chunk.tool_call_chunks:
                idx, cid = tc.get("index"), tc.get("id")
                if cid and cid in calls:  # provider repeats ids every chunk
                    entry = calls[cid]
                elif cid:  # first chunk of a new call
                    cid, entry = register(cid, tc.get("name") or "", "")
                    if idx is not None:
                        by_index[idx] = cid
                else:  # continuation chunks carry only the index
                    cid = by_index.get(idx) if idx is not None else None
                    if cid is None:
                        cid, entry = register(None, tc.get("name") or "", "")
                        if idx is not None:
                            by_index[idx] = cid
                    else:
                        entry = calls[cid]
                name = tc.get("name")
                if name and not entry["announced"] and name != entry["name"]:
                    entry["name"] += name  # fragmented names concatenate
                entry["args"] += tc.get("args") or ""
                if (
                    not entry["announced"]
                    and entry["name"]
                    and _args_complete(entry["args"])
                ):
                    ev = _announce(cid, entry)  # None for the think tool (deferred)
                    if ev is not None:
                        yield ev
            text = _chunk_text(chunk)
            if text:
                yield AgentEvent("token", text)
        elif isinstance(chunk, AIMessage):
            # Complete message from a non-streaming node: whole tool calls.
            for tc in chunk.tool_calls:
                cid = tc.get("id")
                if cid and cid in calls:
                    continue  # already tracked via streamed chunks
                cid, entry = register(
                    cid,
                    tc.get("name") or "tool",
                    json.dumps(tc.get("args") or {}, ensure_ascii=False),
                )
                ev = _announce(cid, entry)  # None for the think tool (deferred)
                if ev is not None:
                    yield ev


async def run_turn(
    user_msg: str,
    session_id: str,
    fake: bool = False,
    model: str | None = None,
    think: bool = True,
):
    """Run one conversational turn.

    Async generator yielding zero or more "reasoning"/"token"/"status"/
    "tool_start"/"tool_end" AgentEvents, then exactly one "usage" event, then
    exactly one "final" (or "error"). Conversation state is checkpointed per
    ``session_id`` via the graph's thread_id config; ``model`` overrides the
    model factory for this session. ``think=False`` suppresses reasoning
    events (and the fake graph's reasoning), so no 💭 trace is produced.
    """
    config = {"configurable": {"thread_id": session_id}}
    # Long-term memory (opt-in via MEMORY_BACKEND): recall relevant facts and
    # inject them into the prompt; remember the exchange after the answer.
    mem = get_memory()
    try:
        # Inside the try: a corrupt memory store must surface as an error event
        # like any other failure, never raise out of the generator.
        recalled = mem.recall(user_msg) if mem else []
        inputs = {"messages": [{"role": "user", "content": inject(recalled, user_msg)}]}
        if recalled:
            yield AgentEvent("status", f"recalled {len(recalled)} memory item(s)")
        # Auto-compaction: if the previous turn's input reached the configured
        # fraction of the context window, compact before running this turn so the
        # context stays bounded. Works for any interface (headless, eval, service),
        # not just the TUI's /compact command.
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
        # Built inside the try: real mode raises here when no model is
        # configured, and that must surface as an "error" event too.
        graph = _graph_for(session_id, fake, model, think)
        # A turn that died between the model node and the tool node leaves a tool
        # call with no result in the checkpoint, and providers reject that
        # history — so the session would answer nothing until it was cleared.
        # Heal it here instead, and say so rather than editing the conversation
        # behind the user's back.
        try:
            healed = await heal_thread(
                graph, config, "respond" if fake else "model"
            )
        except Exception:  # noqa: BLE001 - a failed repair must not block the turn
            healed = 0
        if healed:
            yield AgentEvent(
                "status",
                f"recovered {healed} unfinished tool call(s) from an interrupted "
                "turn — their results are gone, so ask again if an answer below "
                "looks thin",
            )
        # One code path for both modes: the fake graph streams its answer as a
        # complete AIMessage (no token chunks) carrying reasoning_content, so
        # the reasoning panel is exercised and the answer is read back below.
        parts: list[str] = []
        emitted_in = emitted_out = emitted_cache = 0  # live usage already yielded
        last_call_in = 0  # input tokens of the most recent call = context size
        cb_ctx = (
            get_usage_metadata_callback()
            if get_usage_metadata_callback is not None
            else contextlib.nullcontext()
        )
        with cb_ctx as cb:
            async for ev in _stream_events(graph, inputs, config):
                if ev.kind == "reasoning" and not think:
                    continue  # thinking disabled: drop the reasoning trace
                if ev.kind == "token":
                    parts.append(ev.text)
                elif ev.kind == "usage":  # live per-call delta from _stream_events
                    emitted_in += ev.tokens_in
                    emitted_out += ev.tokens_out
                    emitted_cache += ev.tokens_cache
                    # The context is what the *last* call carried, not the sum
                    # over the turn — a tool-using turn re-sends the whole
                    # conversation on every step, so summing would overstate it
                    # several times over.
                    last_call_in = ev.tokens_in or last_call_in
                yield ev
            if parts:
                answer = "".join(parts)
            else:
                # Model/endpoint did not stream token chunks (fake graph, or a
                # non-streaming endpoint); the run still executed and
                # checkpointed, so read the answer back from graph state.
                state = await graph.aget_state(config)
                # _chunk_text, not raw .content: a provider may return content
                # blocks, whose repr would otherwise become the answer (and be
                # passed to .strip() below, and to memory).
                answer = _chunk_text(state.values["messages"][-1])
            tokens_in, tokens_out, tokens_cache = _sum_usage(
                getattr(cb, "usage_metadata", None)
            )
        if mem:
            mem.remember(user_msg, answer)  # persist the exchange for future turns
        # Remember this turn's context size so the next turn can decide whether
        # to auto-compact (see the pre-turn check above). Falls back to the
        # turn total when the provider streamed no per-call usage — then there
        # was a single call and the total *is* that call's input.
        _last_input[session_id] = last_call_in or tokens_in
        # Reconcile: emit only the remainder beyond what streamed live, so the
        # per-call deltas plus this event sum to the authoritative callback total.
        # A provider that never streams per-call usage emits nothing above, so
        # this carries the full total (the original single-event behavior); fake
        # mode has no usage at all, so this is the one all-zero event before final.
        yield AgentEvent(
            "usage", "",
            tokens_in=max(0, tokens_in - emitted_in),
            tokens_out=max(0, tokens_out - emitted_out),
            tokens_cache=max(0, tokens_cache - emitted_cache),
        )
        yield AgentEvent("final", answer)
    except Exception as e:  # surface as an event, never raise into the UI
        yield AgentEvent("error", str(e))
