"""Offline smoke tests — no API keys, no network."""

import json
import time
from typing import cast

from rich.text import Text
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import Input, OptionList, Static
from textual.worker import Worker

from pydantic_ai_agent import adapter, sessions
from pydantic_ai_agent.adapter import run_turn
from pydantic_ai_agent.events import AgentEvent
from pydantic_ai_agent.tui import (
    AgentApp,
    AgentMessageWidget,
    CommandInput,
    ModelScreen,
    SelectScreen,
    ThinkingPanel,
    ToolPanel,
    UserMessageWidget,
    _COMMANDS,
    _HOTKEYS,
    _READY,
    _SPINNER,
    _context_pct,
    _footer_line,
    _model_provider,
)


async def collect(msg: str, session: str) -> list[AgentEvent]:
    return [ev async for ev in run_turn(msg, session, fake=True)]


def _log_statics(app):
    """Static widgets in #log, minus AgentMessageWidget (its renderable is a rich
    Group with no `.plain`), so scraping their text never crashes on the agent
    bubble and never picks up its opaque repr."""
    log = app.query_one("#log", VerticalScroll)
    return [w for w in log.query(Static) if not isinstance(w, AgentMessageWidget)]


def _log_lines(app) -> list[str]:
    return [str(w.render()) for w in _log_statics(app)]


def _statusbar_plain(app) -> str:
    """Plain text of the status bar, whose renderable is always a rich Text."""
    r = app.query_one("#statusbar", Static).render()
    return r.plain if isinstance(r, Text) else str(r)


def _log_text(app) -> str:
    return "\n".join(_log_lines(app))


async def test_adapter_roundtrip():
    events = await collect("hi", "t1")
    finals = [ev for ev in events if ev.kind == "final"]
    errors = [ev for ev in events if ev.kind == "error"]
    assert not errors, f"unexpected error events: {errors}"
    assert len(finals) == 1
    assert "FAKE-OK" in finals[0].text


async def test_tui_roundtrip():
    app = AgentApp(session_id="tui-test", fake=True)
    async with app.run_test() as pilot:
        app.query_one(Input).focus()
        await pilot.press(*"hello")
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        # The replay fake never issues tool calls (plain-string script), so no
        # ToolPanel appears; the fallback rendering must still round-trip: the
        # user's turn as a UserMessageWidget bubble and the agent's answer as an
        # AgentMessageWidget bubble, with the config bar advertising FAKE.
        assert app.query(UserMessageWidget).last()._query == "hello"
        assert "FAKE-OK" in app.query(AgentMessageWidget).last().text
        config = str(app.query_one("#config", Static).render())
        assert "FAKE" in config


async def test_tui_tool_panel_lifecycle():
    """tool_start mounts a collapsed panel; the paired tool_end updates the
    title with status/duration and appends the result snippet to the body.
    (The fake model never calls tools, so the panel path is driven directly.)"""
    start = AgentEvent(
        "tool_start",
        "assistant · word_count …",
        agent="assistant",
        tool="word_count",
        detail='{"text": "hi there"}',
        call_id="call-1",
    )
    end = AgentEvent(
        "tool_end",
        "assistant · word_count ✓ (0.1s)",
        agent="assistant",
        tool="word_count",
        detail="2",
        duration=0.1,
        ok=True,
        call_id="call-1",
    )
    app = AgentApp(session_id="tui-panel", fake=True)
    async with app.run_test() as pilot:
        panel = ToolPanel(start)
        app._logview().mount(panel)
        await pilot.pause()
        assert panel.collapsed, "tool panels must start collapsed"
        panel.finish(end)
        await pilot.pause()
        assert "✅" in panel.title and "0.1s" in panel.title
        assert "\\[assistant] word_count" in panel.title
        # Expand so the collapsed Arguments/Result RichLogs get sized and rendered.
        panel.collapsed = False
        await pilot.pause()
        args_text = "".join(strip.text for strip in panel.args_log.lines)
        result_text = "".join(strip.text for strip in panel.result_log.lines)
        assert '{"text": "hi there"}' in args_text
        assert "2" in result_text


async def test_session_agent_reused_across_turns():
    events1 = await collect("first turn", "reuse")
    agent1 = adapter._sessions[("reuse", True, None, True)]
    events2 = await collect("second turn", "reuse")
    agent2 = adapter._sessions[("reuse", True, None, True)]

    assert any(ev.kind == "final" for ev in events1)
    assert any(ev.kind == "final" for ev in events2)
    assert not [ev for ev in events1 + events2 if ev.kind == "error"]
    assert agent1 is agent2, "the cached agent/session must be reused across turns"


async def test_tui_command_palette_navigate_fill_run():
    """Typing "/" opens the docked command palette filtered from _COMMANDS
    (highlighted 0); ↓/↑ move the highlight, Tab fills the highlighted command
    into the input, and Enter runs it — here /clear collapses the populated log
    back to the single _READY line."""
    app = AgentApp(session_id="tui-palette", fake=True)
    async with app.run_test() as pilot:
        box = app.query_one(CommandInput)
        box.focus()
        await pilot.press(*"hello", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        log = app.query_one("#log", VerticalScroll)
        assert len(list(log.query(Static))) > 1  # a run worth clearing

        palette = app.query_one("#command-list", OptionList)
        await pilot.press("slash", "c")  # "/c"
        await pilot.pause()
        assert palette.display
        matches = [c for c, _ in _COMMANDS if c.startswith("/c")]
        assert len(matches) > 1  # /c is genuinely ambiguous (clear, config)
        ids = [palette.get_option_at_index(i).id for i in range(palette.option_count)]
        assert ids == matches  # palette filtered to the /c* commands, in order
        assert palette.highlighted == 0

        await pilot.press("down")
        assert palette.highlighted == 1  # ↓ advances the highlight
        await pilot.press("up")
        assert palette.highlighted == 0  # ↑ walks it back

        await pilot.press("tab")  # fill the highlighted command
        assert box.value == matches[0]  # e.g. "/clear"

        await pilot.press("enter")  # run it
        await pilot.pause()
        lines = _log_lines(app)
        assert lines == [_READY]


async def test_tui_palette_enter_expands_prefix_to_config():
    """With the palette open, Enter on a bare "/con" expands to the highlighted
    command (/config) before dispatch — the config report prints, not an
    'unknown command' error; and it reflects the running mode/session."""
    app = AgentApp(session_id="cfg-sess", fake=True)
    async with app.run_test() as pilot:
        box = app.query_one(CommandInput)
        box.focus()
        # "/con" -> only /config matches ("/co" is now ambiguous with /compact)
        await pilot.press("slash", *"con")
        await pilot.pause()
        palette = app.query_one("#command-list", OptionList)
        assert palette.display
        assert palette.get_option_at_index(palette.highlighted or 0).id == "/config"

        await pilot.press("enter")  # expand /co -> /config, then dispatch
        await pilot.pause()
        lines = _log_lines(app)
        assert not any("unknown command" in ln for ln in lines)
        assert any("configuration:" in ln for ln in lines)
        assert any("mode" in ln and "FAKE" in ln for ln in lines)
        assert any("cfg-sess" in ln for ln in lines)  # session id reported


async def test_tui_history_recall():
    """With the palette closed, ↑/↓ walk submitted prompt history: newest-first
    on ↑, forward on ↓, and one step past the newest clears the input."""
    app = AgentApp(session_id="tui-history", fake=True)
    async with app.run_test() as pilot:
        box = app.query_one(CommandInput)
        box.focus()
        await pilot.press(*"first", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        await pilot.press(*"second", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()

        palette = app.query_one("#command-list", OptionList)
        assert not palette.display  # closed -> ↑/↓ are history, not palette nav

        await pilot.press("up")
        assert box.value == "second"  # most recent first
        await pilot.press("up")
        assert box.value == "first"  # older
        await pilot.press("down")
        assert box.value == "second"  # forward again
        await pilot.press("down")
        assert box.value == ""  # past the newest -> cleared


async def test_tui_reasoning_panel_and_toggle():
    """Fake mode emits a deterministic reasoning event, so a completed run mounts
    exactly one collapsed 💭 ThinkingPanel. /toggle_thinking flips show_thinking;
    with it off, the next run (which still emits reasoning) mounts no new panel."""
    app = AgentApp(session_id="think-sess", fake=True)
    async with app.run_test() as pilot:
        box = app.query_one(CommandInput)
        box.focus()
        await pilot.press(*"hello", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        panels = list(app.query(ThinkingPanel))
        assert len(panels) == 1
        assert panels[0].collapsed, "reasoning panels must start collapsed"
        assert "💭" in panels[0].title

        assert app.show_thinking is True
        await pilot.press("slash", "t")  # "/t" -> only /toggle_thinking matches
        await pilot.pause()
        await pilot.press("enter")  # expand & run /toggle_thinking
        await pilot.pause()
        assert app.show_thinking is False

        await pilot.press(*"again", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert app.query(UserMessageWidget).last()._query == "again"  # 2nd run ran
        assert len(app.query(ThinkingPanel)) == 1  # no *new* panel while hidden


async def test_tui_help_lists_commands():
    """/help lists every command in _COMMANDS with its description."""
    app = AgentApp(session_id="tui-help", fake=True)
    async with app.run_test() as pilot:
        box = app.query_one(CommandInput)
        box.focus()
        await pilot.press("slash", *"help", "enter")
        await pilot.pause()
        text = _log_text(app)
        for cmd, desc in _COMMANDS:
            assert cmd in text, f"/help omitted command {cmd}"
            assert desc in text, f"/help omitted description for {cmd}"


async def test_tui_new_conversation_resets_session():
    """/new switches to a fresh session id, drops the old session's cached agent
    (so its model context is gone), and clears the log back to _READY."""
    app = AgentApp(session_id="tui-new", fake=True)
    async with app.run_test() as pilot:
        box = app.query_one(CommandInput)
        box.focus()
        await pilot.press(*"hello", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert ("tui-new", True, None, True) in adapter._sessions  # turn cached an agent

        await pilot.press("slash", *"new", "enter")
        await pilot.pause()
        assert app.session_id != "tui-new"  # switched to a fresh conversation
        assert ("tui-new", True, None, True) not in adapter._sessions  # old context dropped

        lines = _log_lines(app)
        assert any("new conversation" in ln for ln in lines)
        assert lines[-1] == _READY
        assert not any("FAKE-OK" in ln for ln in lines)  # prior run cleared


async def test_tui_session_persistence_and_resume(tmp_path, monkeypatch):
    """A completed turn is logged to <session>.jsonl under the sessions store;
    /sessions lists it and /resume NAME replays that past conversation."""
    monkeypatch.setenv("PYDANTIC_AI_SESSIONS_DIR", str(tmp_path))

    app = AgentApp(session_id="alpha", fake=True)
    async with app.run_test() as pilot:
        box = app.query_one(CommandInput)
        box.focus()
        await pilot.press(*"remember this", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()

    assert (tmp_path / "alpha.jsonl").exists()
    turns = sessions.read_transcript("alpha")
    assert len(turns) == 1
    assert turns[0]["query"] == "remember this"
    assert "FAKE-OK" in turns[0]["answer"]

    # A different session can list "alpha" and resume it, replaying the turn.
    app2 = AgentApp(session_id="beta", fake=True)
    async with app2.run_test() as pilot:
        box = app2.query_one(CommandInput)
        box.focus()
        await pilot.press("slash", *"sessions", "enter")
        await pilot.pause()
        text = _log_text(app2)
        assert "alpha" in text  # saved session listed

        # The first app's turn left a cached in-process agent for "alpha"...
        assert [k for k in adapter._sessions if k[0] == "alpha"]

        await pilot.press("slash", *"resume", "space", *"alpha", "enter")
        await pilot.pause()
        assert app2.session_id == "alpha"  # switched to the resumed session
        lines = _log_lines(app2)
        text2 = "\n".join(lines)
        assert "replaying" in text2  # replay banner
        assert any("remember this" in ln for ln in lines)  # the past turn
        # ...and resuming must drop it, for the abandoned id too: stale in-memory
        # history would contradict the transcript just replayed.
        assert not [k for k in adapter._sessions if k[0] in ("alpha", "beta")]


# --- TUI console features: status bar, queue, cancel, collapse, modals, commands ---


def test_format_duration_switches_to_minutes_over_60s():
    """Under a minute stays in seconds; 60s and over switches to minutes+seconds.
    ``precise=False`` drops the decimal for live tick timers."""
    from pydantic_ai_agent.events import format_duration

    assert format_duration(0.7) == "0.7s"
    assert format_duration(45.2) == "45.2s"
    assert format_duration(59.9) == "59.9s"
    # Rounding happens before the unit is chosen, so a value that would render
    # as "60.0s" rolls over instead of printing a 60-second second.
    assert format_duration(59.94) == "59.9s"
    assert format_duration(59.96) == "1m 00s"
    assert format_duration(60) == "1m 00s"
    assert format_duration(65.3) == "1m 05s"
    assert format_duration(154) == "2m 34s"
    assert format_duration(3, precise=False) == "3s"
    assert format_duration(90, precise=False) == "1m 30s"


def test_bindings_have_quit_and_mouse_toggle():
    """In-app selection off; Ctrl+C quits; F2 toggles mouse capture (scroll works
    by default, F2 releases the mouse for plain-drag native selection)."""
    assert AgentApp.ALLOW_SELECT is False
    actions = {b[0]: b[1] for b in AgentApp.BINDINGS}
    assert actions.get("ctrl+q") == "quit"
    assert "ctrl+c" not in actions  # reflexive Ctrl+C warns, never quits
    assert actions.get("f2") == "toggle_mouse"


async def test_prompt_stays_focused_after_clicking_panel(monkeypatch, tmp_path):
    """The prompt keeps focus even after clicking a collapsible panel (which
    would otherwise focus the panel title), so typing always lands in the input."""
    monkeypatch.setenv("PYDANTIC_AI_SESSIONS_DIR", str(tmp_path))
    app = AgentApp(fake=True, session_id="focus-keep")
    async with app.run_test() as pilot:
        box = app.query_one(CommandInput)
        assert app.focused is box
        tool = ToolPanel(
            AgentEvent("tool_start", "Agent · x", tool="x", detail="{}", call_id="c1")
        )
        await app.query_one("#log", VerticalScroll).mount(tool)
        await pilot.pause()
        await pilot.click(tool)
        await pilot.pause()
        await pilot.pause()
        assert app.focused is box  # focus bounced back to the prompt


async def test_model_modal_input_keeps_focus(monkeypatch, tmp_path):
    """The focus guard must NOT steal focus from a modal — the /model picker's
    own input stays focused so typing goes to it."""
    monkeypatch.setenv("PYDANTIC_AI_SESSIONS_DIR", str(tmp_path))
    app = AgentApp(fake=True, session_id="focus-modal")
    async with app.run_test() as pilot:
        app.query_one(CommandInput).value = "/model"
        await pilot.press("enter")
        await pilot.pause()
        modal_input = app.screen.query_one("#modal-input", Input)
        await pilot.pause()
        assert app.focused is modal_input  # modal keeps its own focus


async def test_mouse_captured_by_default_and_f2_toggles(monkeypatch, tmp_path):
    """Mouse is captured at startup (so scroll-wheel/click work); F2 releases it
    for plain-drag native selection, and F2 again re-captures for scrolling."""
    monkeypatch.setenv("PYDANTIC_AI_SESSIONS_DIR", str(tmp_path))
    app = AgentApp(fake=True, session_id="mouse-toggle")
    async with app.run_test() as pilot:
        calls: list = []
        monkeypatch.setattr(
            app._driver, "_disable_mouse_support",
            lambda: calls.append("off"), raising=False,
        )
        monkeypatch.setattr(
            app._driver, "_enable_mouse_support",
            lambda: calls.append("on"), raising=False,
        )
        assert getattr(app, "_mouse_released", False) is False  # captured by default
        app.action_toggle_mouse()
        await pilot.pause()
        assert app._mouse_released is True and calls == ["off"]
        app.action_toggle_mouse()
        await pilot.pause()
        assert app._mouse_released is False and calls == ["off", "on"]


def test_context_pct_computes_and_falls_back():
    """_context_pct maps tokens_in to a whole-percent of the model's context
    window: exact fraction, clamp at 100, prefix-matched windows, and the 128k
    fallback for models absent from the table."""
    cases = [
        ("gpt-4o", 64_000, 50),          # 64k of a 128k window
        ("gpt-3.5-turbo", 16_385, 100),  # exactly full -> 100
        ("gpt-3.5-turbo", 40_000, 100),  # over full -> clamped to 100
        ("o1", 100_000, 50),             # o1 -> 200k window
        ("o1-preview", 100_000, 78),     # ...but o1-preview/o1-mini are 128k,
        ("o1-mini", 100_000, 78),        # and their entries beat the o1 prefix
        ("some-unknown-model", 64_000, 50),  # unknown -> 128k fallback
    ]
    for model, tokens_in, expected in cases:
        assert _context_pct(model, tokens_in) == expected, (model, tokens_in)


def test_footer_line_exact_rendering():
    """The status-bar text is a hard contract the status tests read back. Uses an
    unpriced model so no $cost segment appears (cost is covered separately)."""
    m = "local-model"  # not in _MODEL_PRICING → no $cost segment
    assert (
        _footer_line(m, "openai", 0, 0).plain
        == "local-model · openai · in 0 / out 0 tok"
    )
    assert (
        _footer_line(m, "openai", 100, 50, 0, 50).plain
        == "local-model · openai · ctx 50% of 128k · in 100 / out 50 tok"
    )
    assert (
        _footer_line(m, "openai", 100, 50, 12, 50).plain
        == "local-model · openai · ctx 50% of 128k · in 100 / out 50 tok · cache 12"
    )


def test_footer_line_cost_and_thinking_segments():
    """A priced model appends a $cost segment; passing ``thinking`` appends a
    live on/off indicator. An unpriced model shows no cost."""
    # gpt-4o is priced (2.50 / 10.00 per 1M): (10*2.5 + 20*10)/1e6 = $0.0002.
    priced = _footer_line("gpt-4o", "openai", 10, 20)
    assert "$0.0002" in priced.plain
    assert _footer_line("local-model", "openai", 10, 20, thinking=None).plain.count("$") == 0

    on = _footer_line("local-model", "openai", 0, 0, thinking=True)
    assert on.plain.endswith("thinking on")
    off = _footer_line("local-model", "openai", 0, 0, thinking=False)
    assert off.plain.endswith("thinking off")


def test_cost_helper_prices_known_and_env_override(monkeypatch):
    """_cost prices a known model and returns None for unknown ones; env vars
    override the built-in table for a custom gateway."""
    from pydantic_ai_agent.tui import _cost

    assert _cost("gpt-4o", 1_000_000, 0) == 2.50
    assert _cost("mystery-model", 1_000_000, 1_000_000) is None
    monkeypatch.setenv("OPENAI_INPUT_COST_PER_1M", "1.00")
    monkeypatch.setenv("OPENAI_OUTPUT_COST_PER_1M", "3.00")
    assert _cost("mystery-model", 1_000_000, 1_000_000) == 4.00
    # Each side applies on its own: with only the input price overridden, a known
    # model keeps the table's output price (1.00 in + 10.00 out for gpt-4o)...
    monkeypatch.delenv("OPENAI_OUTPUT_COST_PER_1M")
    assert _cost("gpt-4o", 1_000_000, 1_000_000) == 11.00
    # ...but one override alone still can't price a model the table doesn't know.
    assert _cost("mystery-model", 1_000_000, 1_000_000) is None


def test_model_provider_fake_is_offline():
    """Fake mode reports a fixed offline identity and ignores any override."""
    assert _model_provider(True) == ("scripted-fake", "offline")
    assert _model_provider(True, "gpt-4o") == ("scripted-fake", "offline")


async def test_statusbar_reports_model_and_zero_tokens_after_turn():
    """After one fake turn the docked #statusbar shows model · provider and the
    zeroed token counts, with no ctx segment (idle + zero) and no spinner."""
    app = AgentApp(session_id="statusbar-turn", fake=True)
    async with app.run_test() as pilot:
        box = app.query_one(CommandInput)
        box.focus()
        await pilot.press(*"hello", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        plain = _statusbar_plain(app)
        assert "scripted-fake" in plain and "offline" in plain
        assert "in 0 / out 0 tok" in plain
        assert "ctx" not in plain      # idle + zero tokens -> no ctx segment
        assert "working" not in plain  # turn finished -> no spinner text
        assert plain.endswith("thinking on")  # live reasoning indicator


async def test_statusbar_shows_working_and_spinner_when_busy():
    """While busy the bar appends a spinner glyph and 'working Ns' elapsed."""
    app = AgentApp(session_id="statusbar-busy", fake=True)
    async with app.run_test() as pilot:
        await pilot.pause()
        app._spin = 3
        app._busy = True
        app._turn_started = time.time() - 5
        app._render_statusbar()  # no await after -> the interval tick can't advance _spin
        plain = _statusbar_plain(app)
        assert "working 5s" in plain
        assert _SPINNER[3] in plain
        app._busy = False


async def test_busy_query_is_queued_not_started():
    """Submitting while busy enqueues the message (queue grows, a queued line is
    logged, the bar shows the count) instead of starting a second turn."""
    app = AgentApp(session_id="queue-sess", fake=True)
    async with app.run_test() as pilot:
        box = app.query_one(CommandInput)
        box.focus()
        app._busy = True
        app._turn_started = time.time()
        await pilot.press(*"holdon", "enter")
        await pilot.pause()
        assert app._queue == ["holdon"]  # enqueued, not run
        plain = _statusbar_plain(app)
        assert "1 queued" in plain
        lines = _log_lines(app)
        assert any("queued: holdon" in ln for ln in lines)
        assert not any("FAKE-OK" in ln for ln in lines)  # no turn actually ran
        app._busy = False


async def test_cancel_turn_cancels_worker_and_logs():
    """action_cancel_turn is a no-op when idle, and while busy it cancels the
    running worker and logs a cancelled line."""
    class _RecordingWorker:
        def __init__(self) -> None:
            self.cancelled = False

        def cancel(self) -> None:
            self.cancelled = True

    app = AgentApp(session_id="cancel-sess", fake=True)
    async with app.run_test() as pilot:
        await pilot.pause()
        idle_worker = _RecordingWorker()
        app._busy = False
        app._turn_worker = cast(Worker, idle_worker)
        app.action_cancel_turn()
        assert idle_worker.cancelled is False  # idle -> guard short-circuits

        worker = _RecordingWorker()
        app._busy = True
        app._turn_worker = cast(Worker, worker)
        app.action_cancel_turn()
        assert worker.cancelled is True
        lines = _log_lines(app)
        assert any("cancelled" in ln for ln in lines)
        app._busy = False


async def test_collapse_toggles_flip_panels():
    """Ctrl+O / Ctrl+T actions flip the collapsed state of every tool /
    thinking panel independently, both directions."""
    tool_ev = AgentEvent(
        "tool_start", "assistant · word_count …", agent="assistant",
        tool="word_count", detail='{"text": "hi"}', call_id="c1",
    )
    think_ev = AgentEvent("reasoning", "pondering", agent="assistant")
    app = AgentApp(session_id="collapse-sess", fake=True)
    async with app.run_test() as pilot:
        log = app._logview()
        tool = ToolPanel(tool_ev)
        think = ThinkingPanel(think_ev)
        log.mount(tool)
        log.mount(think)
        await pilot.pause()
        assert tool.collapsed and think.collapsed  # both start collapsed

        app.action_toggle_tools()
        await pilot.pause()
        assert tool.collapsed is False   # tools expanded
        assert think.collapsed is True   # thinking untouched by the tools toggle

        app.action_toggle_thinking_collapse()
        await pilot.pause()
        assert think.collapsed is False  # thinking expanded

        app.action_toggle_tools()
        app.action_toggle_thinking_collapse()
        await pilot.pause()
        assert tool.collapsed is True    # both toggle back to collapsed
        assert think.collapsed is True


async def test_model_command_opens_modal_and_sets_override():
    """Bare /model opens ModelScreen; a name + Enter dismisses it and sets
    model_override, logging the confirmation."""
    app = AgentApp(session_id="model-modal", fake=True)
    async with app.run_test() as pilot:
        box = app.query_one(CommandInput)
        box.focus()
        await pilot.press("slash", *"model", "enter")
        await pilot.pause()
        assert isinstance(app.screen, ModelScreen)

        app.screen.query_one("#modal-input", Input).value = "gpt-4o"
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert not isinstance(app.screen, ModelScreen)  # modal dismissed
        assert app.model_override == "gpt-4o"
        lines = _log_lines(app)
        assert any("model set to gpt-4o" in ln for ln in lines)


async def test_model_command_with_arg_sets_override_directly():
    """/model NAME sets model_override without opening the picker."""
    app = AgentApp(session_id="model-arg", fake=True)
    async with app.run_test() as pilot:
        box = app.query_one(CommandInput)
        box.focus()
        box.value = "/model gpt-4o"
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert not isinstance(app.screen, ModelScreen)  # no modal for the arg form
        assert app.model_override == "gpt-4o"
        lines = _log_lines(app)
        assert any("model set to gpt-4o" in ln for ln in lines)


async def test_resume_command_opens_picker_and_escape_dismisses(tmp_path, monkeypatch):
    """With a saved session present, bare /resume opens SelectScreen; Esc
    dismisses it without switching sessions."""
    monkeypatch.setenv("PYDANTIC_AI_SESSIONS_DIR", str(tmp_path))
    sessions.log_turn("saved-one", "hello", "world")

    app = AgentApp(session_id="resume-picker", fake=True)
    async with app.run_test() as pilot:
        box = app.query_one(CommandInput)
        box.focus()
        await pilot.press("slash", *"resume", "enter")
        await pilot.pause()
        assert isinstance(app.screen, SelectScreen)

        await pilot.press("escape")
        await pilot.pause()
        assert not isinstance(app.screen, SelectScreen)  # dismissed
        assert app.session_id == "resume-picker"         # not resumed


async def test_copy_last_answer_logs_copied():
    """/copy after a turn copies the captured answer and logs a copied line."""
    app = AgentApp(session_id="copy-sess", fake=True)
    async with app.run_test() as pilot:
        box = app.query_one(CommandInput)
        box.focus()
        await pilot.press(*"hello", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert "FAKE-OK" in app._last_answer  # last answer captured for copying

        await pilot.press("slash", *"copy", "enter")
        await pilot.pause()
        lines = _log_lines(app)
        assert any("copied" in ln for ln in lines)


async def test_export_writes_html_and_jsonl(tmp_path, monkeypatch):
    """/export NAME.html and /export NAME.jsonl each write the transcript to the
    session store; the jsonl round-trips the recorded turn."""
    monkeypatch.setenv("PYDANTIC_AI_SESSIONS_DIR", str(tmp_path))
    app = AgentApp(session_id="export-sess", fake=True)
    async with app.run_test() as pilot:
        box = app.query_one(CommandInput)
        box.focus()
        await pilot.press(*"hello", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()

        box.value = "/export export.html"
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()

        box.value = "/export d.jsonl"
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()

    html_path = tmp_path / "export.html"
    jsonl_path = tmp_path / "d.jsonl"
    assert html_path.exists() and jsonl_path.exists()
    assert "FAKE-OK" in html_path.read_text(encoding="utf-8")
    recs = [
        json.loads(ln)
        for ln in jsonl_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(recs) == 1
    assert recs[0]["query"] == "hello"
    assert "FAKE-OK" in recs[0]["answer"]


async def test_hotkeys_lists_shortcuts():
    """/hotkeys prints every keyboard shortcut from _HOTKEYS with its label."""
    app = AgentApp(session_id="hotkeys-sess", fake=True)
    async with app.run_test() as pilot:
        box = app.query_one(CommandInput)
        box.focus()
        await pilot.press("slash", *"hotkeys", "enter")
        await pilot.pause()
        text = _log_text(app)
        assert "keyboard shortcuts:" in text
        for key, desc in _HOTKEYS:
            assert key in text, f"/hotkeys omitted key {key}"
            assert desc in text, f"/hotkeys omitted description {desc}"


async def test_theme_command_switches_theme():
    """/theme changes the active theme and logs the new theme name."""
    app = AgentApp(session_id="theme-sess", fake=True)
    async with app.run_test() as pilot:
        box = app.query_one(CommandInput)
        box.focus()
        before = app.theme
        await pilot.press("slash", *"theme", "enter")
        await pilot.pause()
        assert app.theme != before  # theme actually switched, not just logged
        lines = _log_lines(app)
        assert any("theme:" in ln for ln in lines)


async def test_fake_run_emits_single_zero_usage_before_final():
    """Fake mode yields exactly one all-zero usage event, ahead of the final."""
    events = await collect("hi", "usage-order")
    kinds = [ev.kind for ev in events]
    usages = [ev for ev in events if ev.kind == "usage"]
    assert len(usages) == 1
    u = usages[0]
    assert (u.tokens_in, u.tokens_out, u.tokens_cache) == (0, 0, 0)
    assert kinds.index("usage") < kinds.index("final")


async def test_run_turn_accepts_model_kwarg():
    """run_turn accepts model= and threads it into the per-agent cache key."""
    events = [
        ev async for ev in run_turn("hi", "usage-model", fake=True, model="gpt-4o")
    ]
    assert any(ev.kind == "final" for ev in events)
    assert not any(ev.kind == "error" for ev in events)
    assert ("usage-model", True, "gpt-4o", True) in adapter._sessions


async def test_compact_session_shrinks_and_reseeds():
    """compact_session summarizes older turns and rewrites the stored history: the
    message count drops, a summary seed leads the history, and the kept tail starts
    on a user turn (never a dangling assistant/tool response)."""
    from pydantic_ai.messages import ModelRequest, UserPromptPart

    from pydantic_ai_agent.adapter import compact_session

    sid = "compact-e2e"
    for i in range(4):
        async for _ in run_turn(f"turn {i}", sid, fake=True):
            pass
    # history is keyed by session alone, so /model and /thinking cannot drop it
    before = len(adapter._history[sid])

    res = await compact_session(sid, fake=True)
    assert res["removed"] > 0
    after = adapter._history[sid]
    assert len(after) < before
    seed_text = " ".join(getattr(p, "content", "") for p in after[0].parts)
    assert res["summary"] in seed_text                 # summary seeds the thread
    assert isinstance(after[1], ModelRequest)          # tail begins on a user turn
    assert any(isinstance(p, UserPromptPart) for p in after[1].parts)


async def test_compact_session_noop_on_short_history():
    """With too little history to compact, compact_session is a no-op (removed==0)."""
    from pydantic_ai_agent.adapter import compact_session

    sid = "compact-noop"
    async for _ in run_turn("only one", sid, fake=True):
        pass
    res = await compact_session(sid, fake=True)
    assert res["removed"] == 0


async def test_run_turn_auto_compacts_over_threshold(monkeypatch):
    """AGENT_AUTO_COMPACT makes run_turn compact *before* a turn once the prior
    turn's input reached the configured fraction of the context window — so any
    non-TUI caller (headless, eval, service) gets bounded context. Off by default."""
    from pydantic_ai_agent import adapter
    from pydantic_ai_agent.pricing import context_cap

    sid = "auto-compact"
    for i in range(4):
        async for _ in run_turn(f"turn {i}", sid, fake=True):
            pass
    monkeypatch.delenv("AGENT_AUTO_COMPACT", raising=False)
    adapter._last_input[sid] = 10_000_000
    off = [ev async for ev in run_turn("x", sid, fake=True) if ev.kind == "status"]
    assert not any("auto-compacted" in ev.text for ev in off)

    monkeypatch.setenv("AGENT_AUTO_COMPACT", "0.85")
    adapter._last_input[sid] = int(context_cap("gpt-4.1-mini") * 0.9)
    on = [ev async for ev in run_turn("y", sid, fake=True) if ev.kind == "status"]
    assert any("auto-compacted" in ev.text for ev in on)


# -- thinking toggle + live streaming ---------------------------------------


async def test_run_turn_think_false_emits_no_reasoning():
    """think=False suppresses reasoning events end-to-end. Fake mode's reasoning
    is injected by the adapter, so with think=False there must be zero reasoning
    events (and the turn must still complete with a final)."""
    on = [ev async for ev in run_turn("hi", "think-on", fake=True, think=True)]
    off = [ev async for ev in run_turn("hi", "think-off", fake=True, think=False)]
    assert any(ev.kind == "reasoning" for ev in on)
    assert not any(ev.kind == "reasoning" for ev in off)
    assert any(ev.kind == "final" for ev in off)  # still completes


async def test_toggle_thinking_updates_footer_live():
    """/toggle_thinking flips the footer indicator immediately (before any new
    turn) and stops new reasoning panels from mounting."""
    app = AgentApp(session_id="footer-think", fake=True)
    async with app.run_test() as pilot:
        assert _statusbar_plain(app).endswith("thinking on")
        box = app.query_one(CommandInput)
        box.value = "/toggle_thinking"
        await pilot.press("enter")
        await pilot.pause()
        assert app.show_thinking is False
        assert _statusbar_plain(app).endswith("thinking off")


async def test_no_thinking_app_starts_with_reasoning_off(tmp_path, monkeypatch):
    """AgentApp(think=False) starts with the footer off and mounts no 💭 panel
    for a turn."""
    monkeypatch.setenv("PYDANTIC_AI_SESSIONS_DIR", str(tmp_path))
    app = AgentApp(session_id="no-think", fake=True, think=False)
    async with app.run_test() as pilot:
        assert _statusbar_plain(app).endswith("thinking off")
        app.query_one(CommandInput).focus()
        await pilot.press(*"hi", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        log = app.query_one("#log", VerticalScroll)
        assert not list(log.query(ThinkingPanel))


async def test_streamed_tokens_render_live_with_duration(tmp_path, monkeypatch):
    """token events stream into a single growing AgentMessageWidget, and the
    final event stamps a run duration on its header."""
    monkeypatch.setenv("PYDANTIC_AI_SESSIONS_DIR", str(tmp_path))

    async def streaming(*args, **kwargs):
        yield AgentEvent("token", "Hello ")
        yield AgentEvent("token", "world")
        yield AgentEvent("usage", "", tokens_in=1, tokens_out=2)
        yield AgentEvent("final", "Hello world")

    monkeypatch.setattr("pydantic_ai_agent.tui.run_turn", streaming)
    app = AgentApp(session_id="stream", fake=True)
    async with app.run_test() as pilot:
        app.query_one(CommandInput).value = "stream please"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        bubbles = list(app.query(AgentMessageWidget))
        assert len(bubbles) == 1                 # one bubble, not one-per-token
        assert bubbles[0].text == "Hello world"  # tokens accumulated live
        assert bubbles[0].duration is not None    # duration stamped at final


async def test_tui_prompt_bar_and_fake_turn_mounts_bubbles():
    """The input bar renders as #prompt-row wrapping #prompt-marker (❯) and the
    #prompt CommandInput; a fake turn then mounts a UserMessageWidget bubble
    (._query) and an AgentMessageWidget bubble (.text) into #log with no reflow
    crash, and the log-scrape helper survives the agent bubble's Group renderable."""
    app = AgentApp(session_id="prompt-bar", fake=True)
    async with app.run_test() as pilot:
        row = app.query_one("#prompt-row", Horizontal)
        marker = app.query_one("#prompt-marker", Static)
        prompt = app.query_one("#prompt", CommandInput)
        assert "❯" in str(marker.render())              # prompt marker glyph
        assert row.query_one("#prompt-marker", Static) is marker  # marker in the row
        assert row.query_one("#prompt", CommandInput) is prompt   # input in the row

        prompt.focus()
        await pilot.press(*"ping", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()  # force a reflow now that both bubbles are mounted

        user = app.query(UserMessageWidget).last()
        agent = app.query(AgentMessageWidget).last()
        assert user._query == "ping"                    # user bubble holds the prompt
        assert "FAKE-OK" in agent.text                  # agent bubble holds the answer
        assert _log_text(app)  # scrape survives the agent bubble's Group renderable


# -- regression: exit code + env resolution ---------------------------------


async def test_once_mode_error_propagates_nonzero_return_code(monkeypatch, tmp_path):
    """A --once run whose turn errors must exit non-zero. Regression: the exit
    code was passed positionally to App.exit(result, return_code=0), so it set
    result and left return_code=0, and main.py's `app.return_code` stayed 0."""
    monkeypatch.setenv("PYDANTIC_AI_SESSIONS_DIR", str(tmp_path))

    async def boom(*args, **kwargs):
        yield AgentEvent("error", "kaboom")

    monkeypatch.setattr("pydantic_ai_agent.tui.run_turn", boom)
    app = AgentApp(fake=True, once="trigger", session_id="once-err")
    async with app.run_test():
        await app.workers.wait_for_complete()
    assert app.return_code == 1


def test_empty_model_and_key_env_fall_back(monkeypatch):
    """Empty OPENAI_MODEL / OPENAI_API_KEY (exactly what .env.example ships)
    must still resolve to the documented defaults, not "". Regression:
    .get(key, default) ignores a present-but-empty value that dotenv loads."""
    monkeypatch.setenv("OPENAI_MODEL", "")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("OPENAI_API_BASE", "http://localhost:1234/v1")
    captured: dict = {}

    class _FakeProvider:
        def __init__(self, **kw):
            captured.update(kw)

    class _FakeModel:
        def __init__(self, name, provider=None):
            captured["model"] = name

    monkeypatch.setattr("pydantic_ai.models.openai.OpenAIChatModel", _FakeModel)
    monkeypatch.setattr("pydantic_ai.providers.openai.OpenAIProvider", _FakeProvider)
    from pydantic_ai_agent.agents import _real_model

    _real_model()
    assert captured["model"] == "gpt-4.1-mini"
    assert captured["base_url"] == "http://localhost:1234/v1"
    assert captured["api_key"] == "dummy"
def test_memory_disabled_by_default(monkeypatch):
    """No MEMORY_BACKEND -> no long-term memory (session-only, hermetic)."""
    monkeypatch.delenv("MEMORY_BACKEND", raising=False)
    from pydantic_ai_agent.memory import get_memory

    assert get_memory() is None


def test_local_memory_recall_and_persist(monkeypatch, tmp_path):
    """The local backend persists a fact and recalls it by keyword overlap."""
    monkeypatch.setenv("MEMORY_BACKEND", "local")
    monkeypatch.setenv("MEMORY_DIR", str(tmp_path))
    monkeypatch.setenv("MEMORY_USER", "alice")
    from pydantic_ai_agent.memory import get_memory

    mem = get_memory()
    assert mem is not None
    mem.remember("My favorite color is teal", "Noted your favorite color.")
    assert any("teal" in h for h in mem.recall("what is my favorite color?"))
    assert mem.recall("unrelated stock market forecast") == []


def test_think_text_extracts_thought():
    """_think_text pulls the ``thought`` out of a think call's args, whether the
    framework hands them over as a dict or a JSON string, and falls back cleanly."""
    from pydantic_ai_agent.adapter import _think_text

    assert _think_text({"thought": "plan the review"}) == "plan the review"
    assert _think_text('{"thought": "plan the review"}') == "plan the review"
    assert _think_text("not json") == "not json"
    assert _think_text("") == "(thinking)"


async def test_run_turn_recalls_memory_across_sessions(monkeypatch, tmp_path):
    """Cross-session: a fact remembered in one session is recalled in another
    (memory is scoped by MEMORY_USER, not the session id)."""
    monkeypatch.setenv("MEMORY_BACKEND", "local")
    monkeypatch.setenv("MEMORY_DIR", str(tmp_path))
    monkeypatch.setenv("MEMORY_USER", "bob")
    from pydantic_ai_agent.adapter import run_turn

    async for _ in run_turn("Remember my project is codenamed Falcon", "sess-a", fake=True):
        pass
    events = [ev async for ev in run_turn("what is my project codename?", "sess-b", fake=True)]
    assert any(ev.kind == "status" and "recalled" in ev.text for ev in events)
    assert any(ev.kind == "final" for ev in events)


def test_memory_dir_expanduser(monkeypatch, tmp_path):
    """A MEMORY_DIR with a leading ~ resolves under the home dir, not a literal
    './~' folder in the CWD (regression: expanduser was missing)."""
    from pydantic_ai_agent.memory import get_memory

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("MEMORY_BACKEND", "local")
    monkeypatch.setenv("MEMORY_DIR", "~/mem")
    mem = get_memory()
    assert mem is not None
    assert str(mem._file).startswith(str(tmp_path))
    assert "~" not in str(mem._file)


def test_local_memory_recall_tolerates_corrupt_lines(monkeypatch, tmp_path):
    """A truncated or malformed line in the store is skipped, not fatal.

    Appends are unlocked, so an interrupted or interleaved write can leave a
    broken line behind; recall must keep working or every later turn fails.
    """
    monkeypatch.setenv("MEMORY_BACKEND", "local")
    monkeypatch.setenv("MEMORY_DIR", str(tmp_path))
    monkeypatch.setenv("MEMORY_USER", "carol")
    from pydantic_ai_agent.memory import get_memory

    mem = get_memory()
    mem.remember("My project is codenamed Falcon", "Noted.")
    store = tmp_path / "carol.jsonl"
    store.write_text(
        store.read_text()
        + '{"text": "truncated wri\n'      # invalid JSON
        + '{"nottext": 1}\n'               # valid JSON, missing key
        + '123\n'                           # valid JSON, not an object
    )
    assert any("Falcon" in h for h in mem.recall("what is my project codename?"))


async def test_run_turn_survives_corrupt_memory_store(monkeypatch, tmp_path):
    """A corrupt memory store must not raise out of run_turn: recall happens
    inside the error boundary, so a turn still completes."""
    monkeypatch.setenv("MEMORY_BACKEND", "local")
    monkeypatch.setenv("MEMORY_DIR", str(tmp_path))
    monkeypatch.setenv("MEMORY_USER", "dave")
    (tmp_path / "dave.jsonl").write_text('{"text": "half a line\n')
    from pydantic_ai_agent.adapter import run_turn

    events = [ev async for ev in run_turn("hello", "sess-corrupt", fake=True)]
    assert any(ev.kind == "final" for ev in events)
    assert not any(ev.kind == "error" for ev in events)


async def test_instructions_survive_compaction():
    """The agent must still be instructed after /compact.

    A ``system_prompt=`` lives only inside the first stored request, and
    pydantic-ai re-adds one only when the history is empty — so compaction
    (which rewrites that first message) would strip it permanently. Using
    ``instructions=`` re-applies them on every request instead.
    """
    from pydantic_ai_agent.adapter import _history, compact_session, run_turn

    sid = "compact-instructions"
    for msg in ("one", "two", "three", "four", "five"):
        async for _ in run_turn(msg, sid, fake=True):
            pass
    assert (await compact_session(sid, fake=True))["removed"] > 0
    async for _ in run_turn("after compaction", sid, fake=True):
        pass

    requests = [m for m in _history[sid]
                if type(m).__name__ == "ModelRequest"]
    assert getattr(requests[-1], "instructions", None), (
        "post-compaction request carries no instructions"
    )


def test_safe_id_blocks_traversal_and_caps_length(tmp_path, monkeypatch):
    """A session id becomes a filename, and it is user input.

    It must not escape the store dir, and it must not be long enough to raise
    OSError on write — that error would land after the model call was billed
    but before the answer was printed.
    """
    from pydantic_ai_agent import sessions

    monkeypatch.setenv(sessions.ENV_VAR, str(tmp_path))
    for hostile in ("a/b", "../../etc/passwd", "/abs/path", "..", ".", "", "x" * 300):
        name = sessions._safe_id(hostile)
        assert "/" not in name and name not in ("", ".", "..")
        assert len(name) <= 120
        sessions.log_turn(hostile, "q", "a")  # must not raise
    written = list(tmp_path.glob("*.jsonl"))
    assert written, "no transcript written"
    for path in written:
        assert path.parent == tmp_path  # nothing escaped into a subdirectory


async def test_model_switch_keeps_the_conversation():
    """`/model` and `/thinking` rebuild the agent, not the conversation.

    Both used to be part of the state cache key, so switching either started an
    empty history mid-conversation (and switching back resurrected the
    abandoned one) — silent data loss from a command whose help text promises
    the change applies to "the next query".
    """
    from pydantic_ai_agent.adapter import reset_session, run_turn

    sid = "keeps-history"
    reset_session(sid)
    async for _ in run_turn("my name is Bob", sid, fake=True):
        pass
    async for _ in run_turn("recall it?", sid, fake=True, model="gpt-4o"):        # /model
        pass
    async for _ in run_turn("still?", sid, fake=True, model="gpt-4o", think=False):  # /thinking
        pass

    from pydantic_ai_agent import adapter

    assert len(adapter._history.get(sid) or []) >= 3, "a settings switch dropped the history"
    reset_session(sid)
    assert not adapter._history.get(sid), "/new must still clear the conversation"
