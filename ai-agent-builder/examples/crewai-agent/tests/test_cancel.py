"""Cancelling a turn must stop the crew, not leave it running.

CrewAI's ``kickoff()`` is synchronous, so the adapter runs it on a worker
thread. A Python thread cannot be killed, and CrewAI has no cancel API — so
without an explicit stop signal an abandoned turn keeps running the crew:
spending tokens, writing to long-term memory, and holding its handlers on the
process-global event bus, where a *later* turn would pick up its tool events.

The fake crew below stands in for a slow real one: it steps until told to stop,
which is what makes the difference observable offline.
"""

import asyncio
import time
from types import SimpleNamespace

import pytest

from crewai_agent import adapter
from crewai_agent.adapter import run_turn


class _SteppingCrew:
    """A crew that keeps working until its step callback tells it to stop."""

    def __init__(self, max_steps: int = 2000) -> None:
        self.agents: list = []
        self.step_callback = None
        self.task_callback = None
        self.steps = 0
        self.finished = False
        self.max_steps = max_steps

    def kickoff(self, inputs=None):
        for _ in range(self.max_steps):
            if self.step_callback is not None:
                self.step_callback(SimpleNamespace())  # raises once cancelled
            self.steps += 1
            time.sleep(0.001)
        self.finished = True
        return SimpleNamespace(raw="crew finished")


@pytest.fixture
def stepping_crew(monkeypatch):
    crew = _SteppingCrew()
    monkeypatch.setattr(adapter, "build_crew", lambda **kw: crew)
    return crew


async def test_cancelling_a_turn_stops_the_crew(stepping_crew):
    """Abandoning the stream must halt the crew within a step or two."""
    agen = run_turn("long job", "cancel-stops", fake=True)
    async for _ in agen:  # take one event, then walk away (what Esc does)
        break
    await agen.aclose()

    await asyncio.sleep(0.05)
    settled = stepping_crew.steps
    await asyncio.sleep(0.15)

    assert stepping_crew.steps == settled, (
        f"crew kept working after cancellation ({settled} -> {stepping_crew.steps} steps)"
    )
    assert not stepping_crew.finished, "an abandoned crew ran to completion"
    assert stepping_crew.steps < stepping_crew.max_steps


async def test_cancelling_releases_the_event_bus_handlers(stepping_crew):
    """A zombie crew must not keep handlers registered: the next turn shares the
    process-global bus and would otherwise receive the old crew's tool events."""
    from crewai.events import crewai_event_bus
    from crewai.events.types.tool_usage_events import ToolUsageStartedEvent

    before = len(crewai_event_bus._sync_handlers.get(ToolUsageStartedEvent, []))
    agen = run_turn("long job", "cancel-bus", fake=True)
    async for _ in agen:
        break
    await agen.aclose()
    await asyncio.sleep(0.05)

    after = len(crewai_event_bus._sync_handlers.get(ToolUsageStartedEvent, []))
    assert after == before, f"handlers leaked after cancellation ({before} -> {after})"


async def test_a_cancelled_turn_reports_no_error(stepping_crew):
    """Walking away is not a failure: no error event reaches the interface, and
    nothing from the abandoned exchange is persisted."""
    events = []
    agen = run_turn("long job", "cancel-quiet", fake=True)
    async for ev in agen:
        events.append(ev)
        break
    await agen.aclose()
    await asyncio.sleep(0.1)

    assert not [e for e in events if e.kind == "error"]


async def test_the_next_turn_is_unaffected(stepping_crew, monkeypatch):
    """After a cancellation the adapter is clean: a normal turn still answers."""
    agen = run_turn("long job", "cancel-then-run", fake=True)
    async for _ in agen:
        break
    await agen.aclose()
    await asyncio.sleep(0.05)

    quick = _SteppingCrew(max_steps=1)
    monkeypatch.setattr(adapter, "build_crew", lambda **kw: quick)
    events = [ev async for ev in run_turn("next", "cancel-then-run", fake=True)]
    assert any(e.kind == "final" for e in events)
    assert not [e for e in events if e.kind == "error"]
