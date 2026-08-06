"""Framework adapter: bridges the supervisor team graph to the AgentEvent stream.

Interfaces (TUI, headless CLI, eval) depend only on ``run_turn``. Unlike the
single-agent scaffold this maps a **multi-agent** graph, so it uses
``astream(stream_mode="updates")`` — one payload per node execution — and
attributes each event to the emitting agent (``agent`` field) with a ``depth``
(supervisor = 0, specialists = 1) that the TUI indents.

Per node:
  supervisor -> ``status`` ("route -> X") + ``reasoning`` (routing rationale)
  researcher -> ``tool_start``/``tool_end`` (its web_search) + ``reasoning`` (findings)
  writer     -> ``token`` stream of the final answer

The final answer is the **writer's** message (the last message is the
supervisor routing to "done", not the answer). Usage is summed across the turn.

The specialists are compiled subgraphs, so an ``updates`` payload carries the
node's *whole* state, not just what it added. Messages are therefore de-duped
by id against everything already seen (including the thread's prior turns), or
the answer would come out as a concatenation of the transcript.
"""

import contextlib
import os
import time
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

try:
    from langchain_core.callbacks import get_usage_metadata_callback
except Exception:  # pragma: no cover - older langchain-core
    get_usage_metadata_callback = None

from langgraph.checkpoint.memory import MemorySaver

from .events import AgentEvent, format_duration
from .graph import build_graph, summarize_messages
from .memory import get_memory, inject
from .pricing import context_cap

_DEPTH = {"supervisor": 0, "researcher": 1, "writer": 1}

_graphs: dict[tuple[str, bool, str | None, bool], Any] = {}


#: One checkpointer per session, shared by every graph built for it. The graph
#: must be rebuilt to change model or thinking; the team's conversation must
#: not — keying history off those settings too made `/model` and `/thinking`
#: silently start an empty thread mid-conversation.
_checkpointers: dict[str, Any] = {}


def _checkpointer_for(session_id: str):
    saver = _checkpointers.get(session_id)
    if saver is None:
        saver = _checkpointers[session_id] = MemorySaver()
    return saver


def _graph_for(session_id: str, fake: bool, model: str | None, think: bool):
    key = (session_id, fake, model, think)
    if key not in _graphs:
        _graphs[key] = build_graph(
            fake=fake, model=model, think=think,
            checkpointer=_checkpointer_for(session_id),
        )
    return _graphs[key]


def reset_session(session_id: str) -> None:
    """Drop the cached graphs *and* the conversation so the next turn is fresh."""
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
    """Summarize the older messages in this team's shared thread and rewrite its
    checkpoint so the running context (and ctx%) shrinks, while recent turns stay
    verbatim and the conversation continues coherently.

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
    # The supervisor node writes to `messages` in both the fake and real teams, so
    # attribute the state rewrite to it.
    as_node = "supervisor"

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


def _text_of(content) -> str:
    """Plain text of a message's content.

    Providers may return a list of content blocks rather than a string; joining
    their text keeps a raw ``[{'type': 'text', ...}]`` repr out of the answer.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "".join(parts)
    return str(content or "")


def _strip_tag(content: str) -> str:
    """Remove a leading ``[agent]`` attribution tag for display."""
    if content.startswith("[") and "] " in content:
        return content.split("] ", 1)[1]
    return content


def _sum_usage(usage_metadata) -> tuple[int, int, int]:
    tin = tout = tcache = 0
    for v in (usage_metadata or {}).values():
        tin += int(v.get("input_tokens", 0) or 0)
        tout += int(v.get("output_tokens", 0) or 0)
        tcache += int((v.get("input_token_details") or {}).get("cache_read", 0) or 0)
    return tin, tout, tcache


def _messages_of(payload) -> list:
    return payload.get("messages", []) if isinstance(payload, dict) else []


def _fresh(messages: list, seen: set[str]) -> list:
    """Messages not yet emitted this turn, marking them seen as it goes.

    A specialist node is a compiled subgraph, so its payload repeats the whole
    conversation; only genuinely new messages should become events. The user's
    own message is never echoed back as agent output.
    """
    out = []
    for msg in messages:
        mid = getattr(msg, "id", None)
        if mid is not None:
            if mid in seen:
                continue
            seen.add(mid)
        if isinstance(msg, HumanMessage):
            continue
        out.append(msg)
    return out


_NO_SPECIALIST_ANSWER = (
    "The team ended the turn without drafting a reply. Try rephrasing the "
    "request so the supervisor routes it to the researcher or the writer."
)


def _answer_from(messages: list) -> str:
    """Last substantive agent message — the supervisor's routing lines and bare
    tool-call messages are not the answer.

    Never returns an empty string: the supervisor can route straight to "done"
    without the writer ever running, and a blank answer would sail past the
    headless "did we get an answer?" check and score as a pass.
    """
    for msg in reversed(messages):
        if not isinstance(msg, AIMessage) or getattr(msg, "tool_calls", None):
            continue
        content = _text_of(getattr(msg, "content", ""))
        if content.startswith("[supervisor]") or not content.strip():
            continue
        return _strip_tag(content)
    return _NO_SPECIALIST_ANSWER


async def run_turn(
    user_msg: str,
    session_id: str,
    fake: bool = False,
    model: str | None = None,
    think: bool = True,
):
    """Run one team turn: per-agent status/reasoning/tool events, the writer's
    streamed answer, then exactly one ``usage`` and one ``final`` (or ``error``)."""
    config = {"configurable": {"thread_id": session_id}}
    mem = get_memory()
    pending: dict[str, tuple[str, float]] = {}  # tool_call_id -> (name, start)
    answer_parts: list[str] = []
    last_call_in = 0  # input tokens of the most recent call = context size
    try:
        # Inside the try: a corrupt memory store must surface as an error event
        # like any other failure, never raise out of the generator.
        recalled = mem.recall(user_msg) if mem else []
        inputs = {"messages": [{"role": "user", "content": inject(recalled, user_msg)}]}
        graph = _graph_for(session_id, fake, model, think)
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
        # A turn that died between the supervisor and a tool leaves a tool call
        # with no result in the checkpoint, and providers reject that history —
        # so the session would answer nothing until it was cleared. Heal it here
        # instead, and say so rather than editing the conversation behind the
        # user's back.
        try:
            healed = await heal_thread(graph, config, "supervisor")
        except Exception:  # noqa: BLE001 - a failed repair must not block the turn
            healed = 0
        if healed:
            yield AgentEvent(
                "status",
                f"recovered {healed} unfinished tool call(s) from an interrupted "
                "turn — their results are gone, so ask again if an answer below "
                "looks thin",
            )
        cb_ctx = (
            get_usage_metadata_callback()
            if get_usage_metadata_callback is not None
            else contextlib.nullcontext()
        )
        # Everything already in the thread: a subgraph node replays its whole
        # state, so without this the prior turns' messages (and tool panels)
        # would be re-emitted on every turn.
        prior = await graph.aget_state(config)
        seen: set[str] = {
            mid
            for m in (prior.values or {}).get("messages", [])
            if (mid := getattr(m, "id", None)) is not None
        }
        with cb_ctx as cb:
            async for update in graph.astream(inputs, config, stream_mode="updates"):
                for node, payload in update.items():
                    depth = _DEPTH.get(node, 1)
                    fresh = _fresh(_messages_of(payload), seen)
                    for msg in fresh:
                        # Each AIMessage reports the input size of the call that
                        # produced it; the last one is the live context. Summing
                        # across a delegating turn (every specialist re-sends the
                        # thread) would overstate it several times over.
                        um = getattr(msg, "usage_metadata", None) or {}
                        last_call_in = int(um.get("input_tokens", 0) or 0) or last_call_in
                    for msg in fresh:
                        if isinstance(msg, ToolMessage):
                            name, started = pending.pop(msg.tool_call_id, (msg.name or "tool", time.monotonic()))
                            dt = time.monotonic() - started
                            ok = getattr(msg, "status", "success") != "error"
                            yield AgentEvent(
                                "tool_end", f"{node} · {name} {'✓' if ok else '✗'} ({format_duration(dt)})",
                                agent=node, tool=name, detail=str(msg.content)[:600],
                                duration=dt, ok=ok, call_id=msg.tool_call_id, depth=depth,
                            )
                            continue
                        if isinstance(msg, AIMessage) and msg.tool_calls:
                            for tc in msg.tool_calls:
                                cid = tc.get("id") or tc.get("name") or "tool"
                                pending[cid] = (tc.get("name") or "tool", time.monotonic())
                                yield AgentEvent(
                                    "tool_start", f"{node} · {tc.get('name')} …",
                                    agent=node, tool=tc.get("name") or "tool",
                                    detail=str(tc.get("args") or "")[:400], call_id=cid, depth=depth,
                                )
                            continue
                        text = _strip_tag(_text_of(getattr(msg, "content", "")))
                        if not text:
                            continue
                        if node == "writer":
                            answer_parts.append(text)
                            yield AgentEvent("token", text, agent=node, depth=depth)
                        elif node == "supervisor":
                            nxt = payload.get("next", "") if isinstance(payload, dict) else ""
                            yield AgentEvent("status", f"supervisor → {nxt}", agent=node, depth=depth)
                        else:  # researcher findings
                            if think:
                                yield AgentEvent("reasoning", text, agent=node, depth=depth)
                    # Reasoning from a node's message additional_kwargs (routing rationale).
                    if think:
                        for msg in fresh:
                            rc = (getattr(msg, "additional_kwargs", None) or {}).get("reasoning_content")
                            if rc:
                                yield AgentEvent("reasoning", rc, agent=node, depth=_DEPTH.get(node, 1))
            tokens_in, tokens_out, tokens_cache = _sum_usage(getattr(cb, "usage_metadata", None))
        if not answer_parts:
            # The writer never ran (e.g. the supervisor routed straight to
            # "done"), so recover the last real agent message — never the
            # supervisor's own "route -> done" line.
            state = await graph.aget_state(config)
            answer_parts.append(_answer_from((state.values or {}).get("messages", [])))
        answer = "".join(answer_parts)
        if mem:
            mem.remember(user_msg, answer)  # persist the exchange
        # Context size for the next turn's auto-compact check — the last call's
        # input, falling back to the turn total when no per-call usage arrived.
        _last_input[session_id] = last_call_in or tokens_in
        yield AgentEvent("usage", "", tokens_in=tokens_in, tokens_out=tokens_out, tokens_cache=tokens_cache)
        yield AgentEvent("final", answer)
    except Exception as e:  # surface as an event, never raise into the UI
        yield AgentEvent("error", str(e))
