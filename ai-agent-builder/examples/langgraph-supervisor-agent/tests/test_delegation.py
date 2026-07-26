"""Multi-turn delegation behaviour of the supervisor team.

These cover two bugs that only showed up from the *second* turn of a session,
because the thread is checkpointed and a specialist node is a compiled subgraph
whose ``updates`` payload repeats the whole conversation.
"""

from langgraph_supervisor_agent.adapter import run_turn


async def _turn(msg: str, session: str) -> dict:
    events = [ev async for ev in run_turn(msg, session, fake=True)]
    return {
        "final": next((e.text for e in events if e.kind == "final"), None),
        "tools": [e.tool for e in events if e.kind == "tool_start"],
        "routes": [e.text for e in events if e.kind == "status"],
        "errors": [e.text for e in events if e.kind == "error"],
    }


async def test_every_turn_runs_the_full_team():
    """Turn 2+ must still delegate researcher -> writer.

    The fake supervisor decides by looking for prior specialist output; scanning
    the whole checkpointed thread made every later turn route straight to "done",
    so the writer never ran and the answer became the routing message itself.
    """
    for i, msg in enumerate(("first question", "second question", "third question")):
        result = await _turn(msg, "delegation-multi")
        assert not result["errors"], result["errors"]
        assert result["tools"] == ["web_search"], f"turn {i + 1}: {result['tools']}"
        assert result["final"] and result["final"].startswith("FAKE-OK"), (
            f"turn {i + 1} answered with the routing message: {result['final']!r}"
        )


async def test_answer_is_not_a_transcript_concatenation():
    """The final answer is the writer's message only.

    A specialist subgraph replays the thread, so without de-duping by message id
    the answer accumulated the user's prompt, the supervisor's routing lines and
    the researcher's findings — growing with every turn.
    """
    first = await _turn("about ACME", "delegation-answer")
    second = await _turn("and again", "delegation-answer")

    for result in (first, second):
        assert "[supervisor]" not in (result["final"] or "")
        assert "route ->" not in (result["final"] or "")
        assert "searching" not in (result["final"] or "")
    # The same question yields the same answer; it must not grow turn over turn.
    assert len(second["final"]) == len(first["final"])


async def test_tool_panels_are_not_replayed_from_earlier_turns():
    """Each turn reports only its own tool calls.

    Prior turns' tool messages live in the thread and reappear in every later
    subgraph payload, which duplicated tool panels (and trajectory-eval counts).
    """
    await _turn("first", "delegation-tools")
    await _turn("second", "delegation-tools")
    third = await _turn("third", "delegation-tools")
    assert third["tools"] == ["web_search"], third["tools"]
