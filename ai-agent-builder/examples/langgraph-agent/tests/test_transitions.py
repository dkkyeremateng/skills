"""State-transition matrix — the seams between turns, not the turns themselves.

Every bug found reviewing this scaffold so far has lived in a *transition*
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

from langgraph_agent.adapter import compact_session, reset_session, run_turn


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
    reset_session(sid)


# --- settings changes -------------------------------------------------------


async def test_turn_after_model_switch():
    sid = "t-model"
    reset_session(sid)
    _ok(await _turn("first", sid), "before switch")
    _ok(await _turn("second", sid, model="gpt-4o"), "after /model")
    _ok(await _turn("third", sid, model="gpt-4o", think=False), "after /thinking")


async def test_turn_after_switching_back():
    """Switching away and back must not strand the conversation on a fork."""
    sid = "t-switch-back"
    reset_session(sid)
    _ok(await _turn("first", sid), "original")
    _ok(await _turn("second", sid, model="gpt-4o"), "switched")
    _ok(await _turn("third", sid), "switched back")


# --- lifecycle --------------------------------------------------------------


async def test_turn_after_reset():
    sid = "t-reset"
    reset_session(sid)
    _ok(await _turn("first", sid), "before reset")
    reset_session(sid)
    _ok(await _turn("after a /new", sid), "after reset")


async def test_turn_after_compaction():
    """/compact rewrites history in place; the next turn must still run."""
    sid = "t-compact"
    reset_session(sid)
    for i in range(5):
        _ok(await _turn(f"turn {i}", sid), f"seed {i}")
    await compact_session(sid, fake=True)
    _ok(await _turn("after compaction", sid), "post-compact")


async def test_turn_after_compaction_on_a_fresh_session():
    """Compaction with nothing to compact is a no-op, not a broken session."""
    sid = "t-compact-empty"
    reset_session(sid)
    res = await compact_session(sid, fake=True)
    assert res["removed"] == 0
    _ok(await _turn("still works", sid), "post-noop-compact")


# --- interruption -----------------------------------------------------------


async def test_turn_after_cancelled_turn():
    """Esc closes the generator mid-stream; the next turn must be unaffected.

    A half-consumed turn can leave adapter state behind — a pending tool map, a
    partially written checkpoint, a background worker still running.
    """
    sid = "t-cancel"
    reset_session(sid)
    agen = run_turn("interrupted", sid, fake=True)
    async for _ in agen:  # consume exactly one event, then abandon it
        break
    await agen.aclose()
    _ok(await _turn("after a cancel", sid), "post-cancel")


async def test_turn_after_cancelled_turn_in_another_session():
    sid_a, sid_b = "t-cancel-a", "t-cancel-b"
    for s in (sid_a, sid_b):
        reset_session(s)
    agen = run_turn("interrupted", sid_a, fake=True)
    async for _ in agen:
        break
    await agen.aclose()
    _ok(await _turn("unaffected", sid_b), "other session after cancel")


# --- isolation and odd input ------------------------------------------------


async def test_sessions_do_not_leak_into_each_other():
    sid_a, sid_b = "t-iso-a", "t-iso-b"
    for s in (sid_a, sid_b):
        reset_session(s)
    _ok(await _turn("alpha's secret is 12345", sid_a), "a")
    result = await _turn("what is the secret?", sid_b)
    _ok(result, "b")
    assert "12345" not in (result["final"] or ""), "session A leaked into session B"


@pytest.mark.parametrize("prompt", ["", "   ", "\n", "?" * 500])
async def test_odd_prompts_still_produce_a_terminal_event(prompt):
    """Whatever the input, a turn ends in exactly one final or error — never
    silence, which an interface would read as a hung stream."""
    sid = "t-odd"
    reset_session(sid)
    events = [ev async for ev in run_turn(prompt, sid, fake=True)]
    terminal = [e for e in events if e.kind in ("final", "error")]
    assert len(terminal) == 1, f"{prompt!r} produced {len(terminal)} terminal events"


async def test_repeated_turns_stay_stable():
    """Ten turns in one session: no growth-related failure, still answering."""
    sid = "t-repeat"
    reset_session(sid)
    for i in range(10):
        _ok(await _turn(f"turn {i}", sid), f"turn {i}")


async def test_concurrent_sessions_do_not_interfere():
    """Two sessions advanced concurrently each keep their own conversation."""
    for s in ("t-conc-a", "t-conc-b"):
        reset_session(s)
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


async def test_turn_after_auto_compaction_fires():
    """AGENT_AUTO_COMPACT compacts *before* a turn; that turn must still answer.

    Fake mode reports no usage, so the trigger is primed directly — the point is
    the transition through compaction, not the token accounting that starts it.
    """
    import os

    from langgraph_agent import adapter

    sid = "t-autocompact"
    _reset(sid)
    for i in range(5):
        _ok(await _turn(f"turn {i}", sid), f"seed {i}")
    os.environ["AGENT_AUTO_COMPACT"] = "0.5"
    adapter._last_input[sid] = 10_000_000  # past any context window
    try:
        result = await _turn("after auto-compaction", sid)
    finally:
        os.environ.pop("AGENT_AUTO_COMPACT", None)
    _ok(result, "post-auto-compact")
