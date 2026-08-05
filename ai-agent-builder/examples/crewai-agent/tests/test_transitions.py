"""State-transition matrix — the seams between turns, not the turns themselves.

Every bug found reviewing these scaffolds so far has lived in a *transition*
rather than in a turn: switching model mid-conversation, cancelling, compacting
and continuing, a turn after an error. The rest of the suite exercises one turn
at a time with one set of settings, which is exactly the shape that lets those
through.

Each test here drives a sequence of turns across a change in state and asserts
the agent still works afterwards. All offline (`fake=True`).

Scope: these assert **liveness** — that a transition never leaves the agent
unable to answer. They deliberately do not assert **continuity** (that the
conversation survived), because how history is stored differs per framework;
that is covered by `test_model_switch_keeps_the_conversation` in the smoke
suite. A transition can pass here and still have lost the conversation, so add
a continuity assertion alongside any new transition that should preserve it.
"""

import asyncio

import pytest

from crewai_agent.adapter import run_turn


async def _turn(msg: str, sid: str, **kw) -> dict:
    """Run one turn, returning what an interface would see."""
    events = [ev async for ev in run_turn(msg, sid, fake=True, **kw)]
    return {
        "final": next((e.text for e in events if e.kind == "final"), None),
        "errors": [e.text for e in events if e.kind == "error"],
        "kinds": [e.kind for e in events],
    }


def _ok(result: dict, label: str) -> None:
    assert not result["errors"], f"{label}: {result['errors']}"
    assert result["final"] and result["final"].strip(), f"{label}: no answer"


def _reset(sid: str) -> None:
    """CrewAI holds no per-session state — a fresh crew is built per turn."""



# --- settings changes -------------------------------------------------------


async def test_turn_after_model_switch():
    sid = "t-model"
    _reset(sid)
    _ok(await _turn("first", sid), "before switch")
    _ok(await _turn("second", sid, model="gpt-4o"), "after /model")
    _ok(await _turn("third", sid, model="gpt-4o", think=False), "after /thinking")


async def test_turn_after_switching_back():
    """Switching away and back must not strand the conversation on a fork."""
    sid = "t-switch-back"
    _reset(sid)
    _ok(await _turn("first", sid), "original")
    _ok(await _turn("second", sid, model="gpt-4o"), "switched")
    _ok(await _turn("third", sid), "switched back")


# --- interruption -----------------------------------------------------------


async def test_turn_after_cancelled_turn():
    """Esc closes the generator mid-stream; the next turn must be unaffected.

    A half-consumed turn can leave adapter state behind — a pending tool map, a
    partially written checkpoint, a background worker still running.
    """
    sid = "t-cancel"
    _reset(sid)
    agen = run_turn("interrupted", sid, fake=True)
    async for _ in agen:  # consume exactly one event, then abandon it
        break
    await agen.aclose()
    _ok(await _turn("after a cancel", sid), "post-cancel")


async def test_turn_after_cancelled_turn_in_another_session():
    sid_a, sid_b = "t-cancel-a", "t-cancel-b"
    for s in (sid_a, sid_b):
        _reset(s)
    agen = run_turn("interrupted", sid_a, fake=True)
    async for _ in agen:
        break
    await agen.aclose()
    _ok(await _turn("unaffected", sid_b), "other session after cancel")


# --- isolation and odd input ------------------------------------------------


@pytest.mark.parametrize("prompt", ["", "   ", "\n", "?" * 500])
async def test_odd_prompts_still_produce_a_terminal_event(prompt):
    """Whatever the input, a turn ends in exactly one final or error — never
    silence, which an interface would read as a hung stream."""
    sid = "t-odd"
    _reset(sid)
    events = [ev async for ev in run_turn(prompt, sid, fake=True)]
    terminal = [e for e in events if e.kind in ("final", "error")]
    assert len(terminal) == 1, f"{prompt!r} produced {len(terminal)} terminal events"


async def test_repeated_turns_stay_stable():
    """Ten turns in one session: no growth-related failure, still answering."""
    sid = "t-repeat"
    _reset(sid)
    for i in range(10):
        _ok(await _turn(f"turn {i}", sid), f"turn {i}")


async def test_concurrent_sessions_do_not_interfere():
    """Two sessions advanced concurrently each keep their own conversation."""
    for s in ("t-conc-a", "t-conc-b"):
        _reset(s)
    results = await asyncio.gather(
        _turn("alpha", "t-conc-a"), _turn("beta", "t-conc-b")
    )
    for r, label in zip(results, ("a", "b")):
        _ok(r, label)

async def test_turn_after_memory_store_corrupts(tmp_path, monkeypatch):
    """Long-term memory can be corrupted between turns (appends are unlocked).

    The next turn must still answer — recall runs inside the turn's error
    boundary, so a broken store degrades to "no memory", never a dead session.
    """
    monkeypatch.setenv("MEMORY_BACKEND", "local")
    monkeypatch.setenv("MEMORY_DIR", str(tmp_path))
    monkeypatch.setenv("MEMORY_USER", "transitions")

    sid = "t-mem-corrupt"
    _reset(sid)
    _ok(await _turn("remember: the falcon ships friday", sid), "before corruption")
    (tmp_path / "transitions.jsonl").open("a").write('{"text": "truncated\n')
    _ok(await _turn("when does it ship?", sid), "after corruption")
