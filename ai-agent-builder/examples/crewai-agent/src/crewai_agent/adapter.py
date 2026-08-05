"""Adapter: bridge CrewAI's synchronous kickoff() into an async AgentEvent stream.

CrewAI crews are single-shot pipelines, so a fresh crew is built per turn;
``session_id`` names the conversation but carries no framework state (CrewAI
holds none across kickoffs with memory disabled).

Tool telemetry comes from the process-global ``crewai_event_bus``:
``ToolUsageStarted/Finished/ErrorEvent`` handlers are registered at the start
of each turn and removed (``bus.off``) in a ``finally`` so nothing leaks
between turns. The bus dispatches sync handlers on a thread pool, so arrival
order is not guaranteed — tool_end is paired with its tool_start via CrewAI's
``started_event_id``, and duration comes from the framework's own
``started_at``/``finished_at`` wall-clock pair.

Cancellation: ``kickoff()`` is synchronous, so it runs on a worker thread that
cannot be killed, and CrewAI exposes no cancel API. An abandoned turn therefore
signals a ``threading.Event``: ``emit`` goes quiet, the generator drops its bus
handlers immediately, and the crew unwinds at its next ``step_callback`` /
``task_callback`` boundary. Without that a cancelled turn kept spending tokens,
still wrote to long-term memory, and held handlers on the process-global bus —
where the *next* turn would receive the abandoned crew's tool events.
The coarse ``step_callback``/``task_callback`` status events are kept as a
fallback signal (the fake LLM answers without ever touching a tool).

Reasoning: CrewAI only streams ``AgentReasoning*Event`` when an agent is
configured with ``reasoning=True`` (off by default here to avoid extra LLM
round-trips), so a completed-reasoning handler is registered best-effort — it
surfaces a ``reasoning`` event if the framework emits one. In ``--fake`` mode
the bridge additionally emits one deterministic ``reasoning`` event so the
thinking path is always exercised offline. Passing ``think=False`` suppresses
the reasoning trace: neither the fake deterministic thought nor a real
``AgentReasoning`` event is emitted, so no 💭 panels are produced.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
import time
from typing import Any, AsyncIterator, cast

from crewai import CrewOutput
from crewai.events import crewai_event_bus
from crewai.events.types.tool_usage_events import (
    ToolUsageErrorEvent,
    ToolUsageFinishedEvent,
    ToolUsageStartedEvent,
)

try:  # reasoning events exist in crewai >=1.15 but fire only when an agent has
    # reasoning=True; import defensively so the bridge still works without it.
    from crewai.events.types.reasoning_events import AgentReasoningCompletedEvent
except ImportError:  # pragma: no cover - crewai variant without reasoning events
    AgentReasoningCompletedEvent = None

from .crew import build_crew
from .events import AgentEvent, format_duration
from .memory import get_memory, inject


def _args_snippet(args: Any) -> str:
    """Tool args as a short JSON string (CrewAI sends str on start, dict on end)."""
    if isinstance(args, str):
        return args[:400]
    try:
        return json.dumps(args, default=str)[:400]
    except (TypeError, ValueError):
        return str(args)[:400]


def _duration(ev: Any) -> float:
    """Wall-clock seconds between the paired framework events (0.0 if unknown)."""
    started, finished = getattr(ev, "started_at", None), getattr(ev, "finished_at", None)
    if started and finished:
        return max((finished - started).total_seconds(), 0.0)
    return 0.0


def _usage(crew: Any) -> tuple[int, int, int]:
    """(prompt, completion, cached) tokens from ``crew.usage_metrics``.

    Populated by CrewAI after ``kickoff`` (a ``UsageMetrics`` model on 1.15.x).
    Degrades to zeros if the field is absent/None or the attrs move.
    """
    try:
        um = getattr(crew, "usage_metrics", None)
        if um is None:
            return 0, 0, 0
        return (
            int(getattr(um, "prompt_tokens", 0) or 0),
            int(getattr(um, "completion_tokens", 0) or 0),
            int(getattr(um, "cached_prompt_tokens", 0) or 0),
        )
    except Exception:  # noqa: BLE001 — usage is best-effort telemetry
        return 0, 0, 0


class _CrewCancelled(Exception):
    """Raised inside the worker thread to unwind a crew whose turn was abandoned."""


async def run_turn(
    user_msg: str, session_id: str, fake: bool = False, model: str | None = None,
    think: bool = True,
) -> AsyncIterator[AgentEvent]:
    """Run one crew turn: status/tool events, then exactly one final/error."""
    mem = get_memory()
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[AgentEvent | None] = asyncio.Queue()
    starts: dict[str, float] = {}  # call_id -> monotonic start (duration fallback)
    # Set when the consumer abandons the stream (Esc, or any early break). The
    # worker thread cannot be killed, so this is how an abandoned crew is told
    # to stop: emit() goes quiet and the crew unwinds at its next step boundary.
    cancelled = threading.Event()

    def emit(ev: AgentEvent) -> None:
        if cancelled.is_set():
            # Also guards the loop itself: call_soon_threadsafe on a loop that
            # has since closed raises, and this runs on the worker thread.
            return
        loop.call_soon_threadsafe(queue.put_nowait, ev)

    def _abort_if_cancelled() -> None:
        """Unwind the crew from inside a callback once the turn is abandoned."""
        if cancelled.is_set():
            raise _CrewCancelled

    def _elapsed(ev: Any) -> float:
        """Prefer the framework's started_at/finished_at pair; fall back to our
        own monotonic timer. ToolUsageErrorEvent carries no timestamps, so
        without this fallback every failed tool would report 0.0s."""
        dt = _duration(ev)
        if dt > 0.0:
            return dt
        start = starts.get(getattr(ev, "started_event_id", None) or ev.event_id)
        return max(time.monotonic() - start, 0.0) if start is not None else 0.0

    def on_tool_start(source: Any, ev: ToolUsageStartedEvent) -> None:
        agent = ev.agent_role or "agent"
        starts[ev.event_id] = time.monotonic()
        emit(AgentEvent(
            "tool_start", f"{agent} · {ev.tool_name} …",
            agent=agent, tool=ev.tool_name, detail=_args_snippet(ev.tool_args),
            call_id=ev.event_id,
        ))

    def on_tool_end(source: Any, ev: ToolUsageFinishedEvent) -> None:
        agent, dt = ev.agent_role or "agent", _elapsed(ev)
        emit(AgentEvent(
            "tool_end", f"{agent} · {ev.tool_name} ✓ ({format_duration(dt)})",
            agent=agent, tool=ev.tool_name, detail=str(ev.output)[:600],
            duration=dt, ok=True, call_id=ev.started_event_id or ev.event_id,
        ))

    def on_tool_error(source: Any, ev: ToolUsageErrorEvent) -> None:
        agent, dt = ev.agent_role or "agent", _elapsed(ev)
        emit(AgentEvent(
            "tool_end", f"{agent} · {ev.tool_name} ✗ ({format_duration(dt)})",
            agent=agent, tool=ev.tool_name, detail=str(ev.error)[:600],
            duration=dt, ok=False, call_id=ev.started_event_id or ev.event_id,
        ))

    def on_reasoning(source: Any, ev: Any) -> None:
        if not think:  # thinking disabled: drop the reasoning trace
            return
        agent = getattr(ev, "agent_role", "") or "agent"
        plan = getattr(ev, "plan", "") or ""
        emit(AgentEvent("reasoning", plan[:2000], agent=agent))

    handlers: list[tuple[type, Any]] = [
        (ToolUsageStartedEvent, on_tool_start),
        (ToolUsageFinishedEvent, on_tool_end),
        (ToolUsageErrorEvent, on_tool_error),
    ]
    if AgentReasoningCompletedEvent is not None:  # best-effort real reasoning
        handlers.append((AgentReasoningCompletedEvent, on_reasoning))

    def kickoff() -> None:
        for event_type, handler in handlers:
            crewai_event_bus.on(event_type)(handler)
        try:
            # Inside the try: a corrupt memory store must surface as an error
            # event like any other failure, never raise out of the generator.
            recalled = mem.recall(user_msg) if mem else []
            crew = build_crew(fake=fake, model=model)
            if recalled:
                emit(AgentEvent("status", f"recalled {len(recalled)} memory item(s)"))
            if fake and think:  # deterministic offline thought so the ThinkingPanel runs
                planner = crew.agents[0].role if crew.agents else "Crew"
                emit(AgentEvent(
                    "reasoning",
                    "Planning the crew's approach to the request.",
                    agent=planner,
                ))
            # CrewAI has no cancel API, so its own callbacks are the abort
            # points: they run between steps and tasks, which bounds an
            # abandoned crew to the step already in flight instead of the whole
            # pipeline.
            def _on_step(step: Any) -> None:
                _abort_if_cancelled()
                emit(AgentEvent("status", f"step: {type(step).__name__}"))

            def _on_task(out: Any) -> None:
                _abort_if_cancelled()
                emit(AgentEvent("status", f"task done: {out.description[:60]}"))

            crew.step_callback = _on_step
            crew.task_callback = _on_task
            _abort_if_cancelled()  # nothing to do if the turn is already gone
            result = crew.kickoff(inputs={"topic": inject(recalled, user_msg)})
            crewai_event_bus.flush(timeout=5.0)  # drain in-flight tool handlers
            # Exactly one usage event per turn, BEFORE final. Fake runs never
            # touch a provider, so counts stay zero.
            tin, tout, tcache = (0, 0, 0) if fake else _usage(crew)
            answer = cast(CrewOutput, result).raw
            if mem:
                mem.remember(user_msg, answer)  # persist the exchange
            emit(AgentEvent(
                "usage", "", tokens_in=tin, tokens_out=tout, tokens_cache=tcache
            ))
            emit(AgentEvent("final", answer))
        except _CrewCancelled:
            # The consumer is gone: no error event (there is nobody to show it
            # to) and nothing remembered — the user abandoned this exchange.
            pass
        except Exception as e:  # noqa: BLE001 — surfaced to the UI as an event
            crewai_event_bus.flush(timeout=5.0)
            emit(AgentEvent("error", str(e)))
        finally:
            for event_type, handler in handlers:
                crewai_event_bus.off(event_type, handler)
            loop.call_soon_threadsafe(queue.put_nowait, None)  # sentinel

    task = asyncio.create_task(asyncio.to_thread(kickoff))
    # A crew that outlives its turn would otherwise keep its handlers on the
    # process-global bus, so its tool events would surface in the *next* turn.
    task.add_done_callback(lambda t: t.cancelled() or t.exception())
    try:
        while (ev := await queue.get()) is not None:
            yield ev
        await task
    finally:
        cancelled.set()
        for event_type, handler in handlers:
            with contextlib.suppress(Exception):  # kickoff may have removed them
                crewai_event_bus.off(event_type, handler)
