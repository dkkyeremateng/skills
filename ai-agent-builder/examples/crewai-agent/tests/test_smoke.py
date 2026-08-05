"""Offline smoke tests — no API keys, no network.

The plain fake LLM answers on its first ReAct iteration without touching a
tool, so no ToolUsage events fire on that path (verified); tool-event tests
drive CrewAI's real tool-execution loop with a scripted tool-calling fake.
"""

import json
import time
from typing import Any, cast

import pytest
from crewai import Process
from crewai.events import crewai_event_bus
from crewai.events.types.tool_usage_events import ToolUsageStartedEvent
from rich.text import Text
from textual.containers import VerticalScroll
from textual.widgets import Input, OptionList, Static
from textual.worker import Worker

from crewai_agent import sessions
from crewai_agent.adapter import run_turn
from crewai_agent.crew import FakeLLM, build_crew
from crewai_agent.events import AgentEvent
from crewai_agent.tui import (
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
    _context_pct,
    _footer_line,
    _model_provider,
    _SPINNER,
)


def _log_text(app) -> str:
    """The activity log rendered as one plain string.

    AgentMessageWidget is a Static subclass whose renderable is a rich Group
    (no ``.plain``/``.visual.plain``), so scrape its ``.text`` directly instead
    of stringifying the Group; every other Static renders to a plain string.
    """
    log = app.query_one("#log", VerticalScroll)
    parts: list[str] = []
    for w in log.query(Static):
        if isinstance(w, AgentMessageWidget):
            parts.append(w.text)
        else:
            parts.append(str(w.render()))
    return "\n".join(parts)


def _statusbar_plain(app) -> str:
    """Plain text of the status bar, whose renderable is always a rich Text."""
    r = app.query_one("#statusbar", Static).render()
    return r.plain if isinstance(r, Text) else str(r)


@pytest.fixture(autouse=True)
def _isolate_sessions(tmp_path, monkeypatch):
    """Redirect the transcript store into the test's tmp dir so every turn a
    TUI completes writes there instead of the developer's real home dir."""
    monkeypatch.setenv("CREWAI_AGENT_SESSIONS_DIR", str(tmp_path))
    return tmp_path


class ToolCallingFakeLLM(FakeLLM):
    """Scripted fake: first call requests the word_count tool, second call
    answers — drives CrewAI's real tool-execution loop (and thus real
    ToolUsageStarted/FinishedEvents) fully offline."""

    calls: int = 0

    def call(self, messages, tools=None, callbacks=None, available_functions=None,
             from_task=None, from_agent=None, response_model=None) -> str:
        self.calls += 1
        if self.calls == 1:
            text = (
                "Thought: I should count the words first.\n"
                "Action: Word count\n"
                'Action Input: {"text": "hello brave new world"}'
            )
        else:
            text = "Thought: Done.\nFinal Answer: FAKE-OK counted"
        return self._apply_stop_words(text)


def _build_tool_crew(fake: bool = False, model: str | None = None) -> Any:
    """build_crew(fake=True) with the researcher swapped to the scripted fake."""
    crew = build_crew(fake=True)
    llm = ToolCallingFakeLLM(model="fake-tool-llm")
    crew.agents[0].llm = llm
    task_agent = crew.tasks[0].agent
    assert task_agent is not None
    task_agent.llm = llm
    return crew


async def test_adapter_round_trip():
    events = [ev async for ev in run_turn("hi", "t1", fake=True)]
    finals = [ev for ev in events if ev.kind == "final"]
    errors = [ev for ev in events if ev.kind == "error"]
    assert errors == [], f"unexpected error events: {errors}"
    assert len(finals) == 1
    assert "FAKE-OK" in finals[0].text
    assert events[-1].kind == "final"  # final is always the last event


async def test_adapter_tool_events(monkeypatch):
    """The bus bridge emits a paired tool_start/tool_end for a real tool call
    and unsubscribes its handlers when the turn ends."""
    monkeypatch.setattr("crewai_agent.adapter.build_crew", _build_tool_crew)
    before = crewai_event_bus._sync_handlers.get(ToolUsageStartedEvent, frozenset())

    events = [ev async for ev in run_turn("hi", "t2", fake=True)]

    starts = [ev for ev in events if ev.kind == "tool_start"]
    ends = [ev for ev in events if ev.kind == "tool_end"]
    assert len(starts) == 1 and len(ends) == 1
    start, end = starts[0], ends[0]
    assert start.call_id and start.call_id == end.call_id  # paired
    assert start.agent == "Senior Research Analyst"
    assert "hello brave new world" in start.detail          # args JSON
    assert end.ok and "4 words" in end.detail               # tool result
    assert end.duration >= 0.0
    assert [ev for ev in events if ev.kind == "final"]      # still finishes

    after = crewai_event_bus._sync_handlers.get(ToolUsageStartedEvent, frozenset())
    assert after == before  # per-turn handlers removed — no cross-turn leak


async def test_tui_round_trip():
    """Fake path fires no ToolUsage events, so the TUI must round-trip via
    the mounted message bubbles + task-status line."""
    app = AgentApp(fake=True)
    async with app.run_test() as pilot:
        await pilot.press(*"hello crew", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert app.query(UserMessageWidget).last()._query == "hello crew"   # user echo bubble
        assert "FAKE-OK" in app.query(AgentMessageWidget).last().text      # agent answer bubble
        assert "task done:" in _log_text(app)   # task_callback status line
        assert not app.query(ToolPanel)          # no tool usage on the plain fake path


async def test_tui_tool_panel(monkeypatch):
    r"""A real tool call renders as a collapsible ToolPanel whose title carries
    the agent, the tool, completion (✅) and a duration in the
    `🛠 \[<agent>] <tool> ✅ (Xs)` shape."""
    monkeypatch.setattr("crewai_agent.adapter.build_crew", _build_tool_crew)
    app = AgentApp(fake=True)
    async with app.run_test() as pilot:
        await pilot.press(*"hello crew", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        panels = list(app.query(ToolPanel))
        # CrewAI's real ReAct loop may surface the tool under both its raw and
        # normalized names (distinct call_ids -> two panels); the stable
        # contract is a *completed* panel for the word-count tool.
        done = [p for p in panels if "✅" in str(p.title)]
        assert done, [str(p.title) for p in panels]
        panel = done[0]
        title = str(panel.title)
        assert "Senior Research Analyst" in title                # agent
        assert "word count" in title.lower().replace("_", " ")   # tool
        assert "✅" in title and "s)" in title                    # completion + duration
        assert panel.collapsed                                    # starts collapsed


def test_crew_wiring():
    crew = build_crew(fake=True)
    assert len(crew.agents) == 2
    assert len(crew.tasks) == 2
    assert crew.tasks[1].context == [crew.tasks[0]]  # writer consumes research
    assert crew.process == Process.sequential


# -- command palette --------------------------------------------------------

async def test_tui_command_palette_tab_accept_and_run():
    """Typing '/' opens the docked command palette filtered from _COMMANDS —
    each option carries its command as the option id, highlight starting at 0.
    Tab fills the highlighted command into the input and Enter dispatches it:
    '/c' narrows to the /c* commands, Tab accepts the first (/clear), and Enter
    collapses the populated log back to the single ready line."""
    app = AgentApp(fake=True)
    async with app.run_test() as pilot:
        box = app.query_one(CommandInput)
        palette = app.query_one("#command-list", OptionList)

        # a real run first, so /clear has something to collapse
        await pilot.press(*"hello crew", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        log = app.query_one("#log", VerticalScroll)
        assert len(list(log.query(Static))) > 1

        box.focus()
        await pilot.press("slash", "c")
        await pilot.pause()
        assert palette.display  # palette opened on '/'
        ids = [palette.get_option_at_index(i).id for i in range(palette.option_count)]
        assert ids == [c for c, _ in _COMMANDS if c.startswith("/c")]
        assert palette.highlighted == 0

        await pilot.press("tab")
        await pilot.pause()
        assert box.value == ids[0] == "/clear"  # highlighted command filled in

        await pilot.press("enter")
        await pilot.pause()
        lines = [str(w.render()) for w in log.query(Static)]
        assert lines == [_READY]  # /clear ran: log collapsed to the ready line


async def test_tui_palette_arrows_and_enter_expands_prefix():
    """↑/↓ move the palette highlight, and Enter on a bare '/prefix' expands to
    the highlighted command before dispatch. '/c' lists /clear then /config;
    ↓ ↑ ↓ leaves /config highlighted, and Enter (no Tab) expands '/c' to
    /config and runs it, printing the configuration block with the FAKE mode."""
    app = AgentApp(fake=True)
    async with app.run_test() as pilot:
        box = app.query_one(CommandInput)
        palette = app.query_one("#command-list", OptionList)
        box.focus()
        await pilot.press("slash", "c")
        await pilot.pause()
        matches = [c for c, _ in _COMMANDS if c.startswith("/c")]
        assert palette.option_count == len(matches) and palette.highlighted == 0

        await pilot.press("down")
        assert palette.highlighted == 1
        await pilot.press("up")
        assert palette.highlighted == 0
        await pilot.press("down")
        assert palette.get_option_at_index(palette.highlighted).id == matches[1] == "/config"
        assert box.value == "/c"  # arrows never touched the draft

        await pilot.press("enter")  # bare '/c' expands to highlighted /config
        await pilot.pause()
        log = app.query_one("#log", VerticalScroll)
        lines = [str(w.render()) for w in log.query(Static)]
        assert any("configuration:" in ln for ln in lines)
        assert any("FAKE" in ln for ln in lines)  # /config surfaces the app's mode


async def test_tui_history_recall_with_palette_closed():
    """With the palette closed, ↑ recalls prior prompts newest-first and ↓
    walks back down to the empty draft. Two turns are submitted, then ↑↑
    surface the newer then older prompt and ↓↓ return through newer to empty."""
    app = AgentApp(fake=True)
    async with app.run_test() as pilot:
        box = app.query_one(CommandInput)
        await pilot.press(*"first topic", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        await pilot.press(*"second topic", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert box.value == ""  # cleared after submit

        await pilot.press("up")
        assert box.value == "second topic"  # most recent first
        await pilot.press("up")
        assert box.value == "first topic"   # older
        await pilot.press("down")
        assert box.value == "second topic"  # back toward the draft
        await pilot.press("down")
        assert box.value == ""              # past the newest -> empty draft


# -- reasoning panel --------------------------------------------------------

async def test_tui_reasoning_panel_mounts_collapsed():
    """Fake mode emits a deterministic reasoning event, so a collapsed
    ThinkingPanel titled with 💭 mounts in the log for an ordinary turn."""
    app = AgentApp(fake=True)
    async with app.run_test() as pilot:
        await pilot.press(*"hello crew", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        panels = list(app.query(ThinkingPanel))
        assert len(panels) >= 1
        assert panels[0].collapsed
        assert "💭" in str(panels[0].title)


async def test_tui_toggle_thinking_controls_panel():
    """/toggle_thinking flips app.show_thinking; while it is False the next
    turn's reasoning event mounts no new ThinkingPanel."""
    app = AgentApp(fake=True)
    async with app.run_test() as pilot:
        # default: reasoning shown -> a panel mounts
        await pilot.press(*"topic one", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert app.show_thinking is True
        panels_before = len(app.query(ThinkingPanel))
        assert panels_before >= 1

        # /toggle_thinking (via the palette) flips the flag off
        await pilot.press("slash", "t")  # '/t' uniquely matches /toggle_thinking
        await pilot.pause()
        await pilot.press("tab")
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert app.show_thinking is False

        # a fresh turn still emits the reasoning event but mounts no new panel
        await pilot.press(*"topic two", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert len(app.query(ThinkingPanel)) == panels_before  # nothing added


# -- commands & sessions ----------------------------------------------------

async def test_tui_help_lists_every_command():
    """/help prints the header plus every command and its description from
    _COMMANDS — the single source of truth the palette also reads."""
    app = AgentApp(fake=True)
    async with app.run_test() as pilot:
        await pilot.press("slash", "h", "e")  # '/he' matches only /help (/hotkeys is /ho…)
        await pilot.pause()
        await pilot.press("tab")
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        log = app.query_one("#log", VerticalScroll)
        text = "\n".join(str(w.render()) for w in log.query(Static))
        assert "commands:" in text
        for cmd, desc in _COMMANDS:
            assert cmd in text and desc in text


async def test_tui_new_starts_fresh_conversation():
    """/new assigns a fresh session id, clears the transcript view, and drops
    back to the ready line; the prior run's panels go with it."""
    app = AgentApp(fake=True)
    async with app.run_test() as pilot:
        await pilot.press(*"a topic", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        log = app.query_one("#log", VerticalScroll)
        assert len(list(log.query(Static))) > 1
        old_sid = app.session_id

        await pilot.press("slash", "n")  # '/n' uniquely matches /new
        await pilot.pause()
        await pilot.press("tab")
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()

        assert app.session_id != old_sid       # a brand-new conversation id
        lines = [str(w.render()) for w in log.query(Static)]
        assert lines[-1] == _READY             # ends on the ready line
        assert any("new conversation:" in ln for ln in lines)
        assert not app.query(ThinkingPanel)    # prior run's panels cleared


async def test_tui_turn_persists_transcript(tmp_path):
    """A completed turn appends one (query, answer) record to the session's
    JSONL transcript under CREWAI_AGENT_SESSIONS_DIR."""
    app = AgentApp(fake=True)
    async with app.run_test() as pilot:
        sid = app.session_id  # assigned on mount
        await pilot.press(*"persist me", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()

    turns = sessions.read_transcript(sid)
    assert len(turns) == 1
    assert turns[0]["query"] == "persist me"
    assert "FAKE-OK" in turns[0]["answer"]


async def test_tui_sessions_lists_and_resume_replays(tmp_path):
    """/sessions lists saved transcripts and /resume NAME replays a saved one
    into the log and adopts its session id."""
    sessions.log_turn("earlier", "what is rust?", "Rust is a systems language.")
    app = AgentApp(fake=True)
    async with app.run_test() as pilot:
        box = app.query_one(CommandInput)
        log = app.query_one("#log", VerticalScroll)

        await pilot.press("slash", "s")  # '/s' uniquely matches /sessions
        await pilot.pause()
        await pilot.press("tab")
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        lines = [str(w.render()) for w in log.query(Static)]
        assert any("saved sessions:" in ln for ln in lines)
        assert any("earlier" in ln for ln in lines)

        await pilot.press("slash", "r")  # '/r' uniquely matches /resume
        await pilot.pause()
        await pilot.press("tab")
        await pilot.pause()
        assert box.value == "/resume"
        await pilot.press(*" earlier", "enter")
        await pilot.pause()

        assert app.session_id == "earlier"  # adopted the resumed id
        lines = [str(w.render()) for w in log.query(Static)]
        assert any("resumed session: earlier" in ln for ln in lines)
        assert app.query(UserMessageWidget).last()._query == "what is rust?"                 # replayed query
        assert "Rust is a systems language." in app.query(AgentMessageWidget).last().text   # replayed answer

# -- pure helpers -----------------------------------------------------------

def test_format_duration_switches_to_minutes_over_60s():
    """Under a minute stays in seconds; 60s and over switches to minutes+seconds.
    ``precise=False`` drops the decimal for live tick timers."""
    from crewai_agent.events import format_duration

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
    monkeypatch.setenv("CREWAI_AGENT_SESSIONS_DIR", str(tmp_path))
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
    monkeypatch.setenv("CREWAI_AGENT_SESSIONS_DIR", str(tmp_path))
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
    monkeypatch.setenv("CREWAI_AGENT_SESSIONS_DIR", str(tmp_path))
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


def test_model_provider_fake_is_offline_identity():
    """Fake mode reports the fixed offline identity the status bar renders."""
    assert _model_provider(True) == ("scripted-fake", "offline")


def test_context_pct_prefix_match_fallback_and_clamp():
    """ctx% divides tokens by the model's context window (prefix-matched),
    falls back to 128k for unknown models, and clamps at 100."""
    assert _context_pct("gpt-4o", 64_000) == 50            # 64k of the 128k gpt-4o cap
    assert _context_pct("gpt-3.5-turbo", 16_385) == 100    # prefix picks the 16,385 cap
    assert _context_pct("totally-unknown", 128_000) == 100  # unknown -> 128k fallback
    assert _context_pct("gpt-4o", 256_000) == 100          # over capacity clamps at 100


def test_footer_line_plain_base_and_full():
    """The status-bar text is model · provider · [ctx] · in/out tok · [cache],
    with the optional segments present only when supplied. Uses an unpriced
    model so no $cost segment appears (cost is covered separately)."""
    m = "local-model"  # not in _MODEL_PRICING → no $cost segment
    base = _footer_line(m, "openai", 100, 50).plain
    assert base == "local-model · openai · in 100 / out 50 tok"
    full = _footer_line(m, "openai", 100, 50, tokens_cache=20, ctx_pct=25).plain
    assert full == "local-model · openai · ctx 25% of 128k · in 100 / out 50 tok · cache 20"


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
    from crewai_agent.tui import _cost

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


# -- status bar -------------------------------------------------------------

async def test_tui_statusbar_after_turn_shows_identity_and_zero_tokens():
    """After one fake turn the status bar renders the offline identity with
    zero tokens and no leftover spinner/queue (busy cleared in the finally)."""
    app = AgentApp(fake=True)
    async with app.run_test() as pilot:
        await pilot.press(*"hello crew", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        bar = _statusbar_plain(app)
        assert bar == _footer_line("scripted-fake", "offline", 0, 0).plain + " · thinking on"
        assert "in 0 / out 0 tok" in bar


async def test_tui_statusbar_shows_working_and_spinner_when_busy():
    """While busy the bar appends a spinner glyph and a live 'working Ns'
    elapsed timer."""
    app = AgentApp(fake=True)
    async with app.run_test() as pilot:
        app._busy = True
        app._turn_started = time.time() - 3.0
        app._render_statusbar()  # synchronous; read before any tick can fire
        bar = _statusbar_plain(app)
        assert "working 3s" in bar
        assert any(glyph in bar for glyph in _SPINNER)


# -- message queue while busy ----------------------------------------------

async def test_tui_busy_query_enqueues_instead_of_running():
    """Submitting a query while a turn runs enqueues it (queue grows, a queued
    line appears, and the bar shows the pending count) instead of starting."""
    app = AgentApp(fake=True)
    async with app.run_test() as pilot:
        box = app.query_one(CommandInput)
        app._busy = True  # simulate a turn already in flight
        box.focus()
        box.value = "queued query"
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert app._queue == ["queued query"]
        log = app.query_one("#log", VerticalScroll)
        text = "\n".join(str(w.render()) for w in log.query(Static))
        assert "queued: queued query" in text
        bar = _statusbar_plain(app)
        assert "1 queued" in bar


# -- esc cancels the running turn ------------------------------------------

async def test_tui_esc_cancels_running_turn():
    """action_cancel_turn is a no-op when idle and cancels the live worker +
    logs a cancelled line when busy."""
    class _Recorder:
        def __init__(self) -> None:
            self.cancels = 0

        def cancel(self) -> None:
            self.cancels += 1

    app = AgentApp(fake=True)
    async with app.run_test() as pilot:
        rec = _Recorder()
        app._turn_worker = cast(Worker, rec)
        app._busy = False
        app.action_cancel_turn()
        assert rec.cancels == 0  # idle: nothing to cancel

        app._busy = True
        app.action_cancel_turn()
        assert rec.cancels == 1  # busy: the worker is cancelled once
        log = app.query_one("#log", VerticalScroll)
        text = "\n".join(str(w.render()) for w in log.query(Static))
        assert "turn cancelled" in text


# -- collapse toggles -------------------------------------------------------

async def test_tui_collapse_toggles_flip_only_their_panels():
    """Ctrl+O toggles tool panels and Ctrl+T toggles thinking panels, each
    leaving the other kind untouched."""
    app = AgentApp(fake=True)
    async with app.run_test() as pilot:
        log = app.query_one("#log", VerticalScroll)
        log.mount(ToolPanel(AgentEvent("tool_start", "Analyst · Word count …",
                                       detail="args", call_id="c1")))
        log.mount(ThinkingPanel(AgentEvent("reasoning", "planning", agent="Analyst")))
        await pilot.pause()
        tool = app.query_one(ToolPanel)
        think = app.query_one(ThinkingPanel)
        assert tool.collapsed and think.collapsed  # both mount collapsed

        app.action_toggle_tools()
        assert tool.collapsed is False and think.collapsed is True  # only tools moved
        app.action_toggle_tools()
        assert tool.collapsed is True

        app.action_toggle_thinking_collapse()
        assert think.collapsed is False and tool.collapsed is True  # only thinking moved
        app.action_toggle_thinking_collapse()
        assert think.collapsed is True


# -- modal /model -----------------------------------------------------------

async def test_tui_model_command_opens_modal_and_sets_override():
    """/model with no arg opens ModelScreen; entering a name applies it as the
    override for the next query."""
    app = AgentApp(fake=True)
    async with app.run_test() as pilot:
        assert app.model_override is None
        await pilot.press("slash", "m")  # '/m' uniquely matches /model
        await pilot.pause()
        await pilot.press("tab")
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, ModelScreen)

        app.screen.query_one("#modal-input", Input).value = "gpt-4o"
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert not isinstance(app.screen, ModelScreen)  # modal dismissed
        assert app.model_override == "gpt-4o"
        log = app.query_one("#log", VerticalScroll)
        text = "\n".join(str(w.render()) for w in log.query(Static))
        assert "model set to gpt-4o" in text


async def test_tui_model_command_with_arg_sets_directly():
    """/model NAME sets the override without opening the modal."""
    app = AgentApp(fake=True)
    async with app.run_test() as pilot:
        box = app.query_one(CommandInput)
        box.focus()
        box.value = "/model claude-sonnet"
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert app.model_override == "claude-sonnet"
        assert not isinstance(app.screen, ModelScreen)  # arg form skips the picker
        log = app.query_one("#log", VerticalScroll)
        text = "\n".join(str(w.render()) for w in log.query(Static))
        assert "model set to claude-sonnet" in text


# -- modal /resume ----------------------------------------------------------

async def test_tui_resume_no_arg_opens_picker_and_esc_dismisses():
    """With a saved session present, /resume (no arg) opens SelectScreen and
    Escape dismisses it without resuming."""
    sessions.log_turn("saved-one", "q1", "a1")
    app = AgentApp(fake=True)
    async with app.run_test() as pilot:
        start_sid = app.session_id
        await pilot.press("slash", "r")  # '/r' uniquely matches /resume
        await pilot.pause()
        await pilot.press("tab")
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, SelectScreen)

        await pilot.press("escape")
        await pilot.pause()
        assert not isinstance(app.screen, SelectScreen)  # picker dismissed
        assert app.session_id == start_sid  # cancel resumed nothing


# -- /copy /export /hotkeys /theme -----------------------------------------

async def test_tui_copy_reports_empty_then_copies_last_answer():
    """/copy says there is nothing before a turn, then copies the last answer
    after one completes."""
    app = AgentApp(fake=True)
    async with app.run_test() as pilot:
        log = app.query_one("#log", VerticalScroll)
        app._command("/copy")
        await pilot.pause()
        text = "\n".join(str(w.render()) for w in log.query(Static))
        assert "nothing to copy yet" in text

        await pilot.press(*"hello crew", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert "FAKE-OK" in app._last_answer
        app._command("/copy")
        await pilot.pause()
        text = "\n".join(str(w.render()) for w in log.query(Static))
        assert "copied last answer to the clipboard" in text


async def test_tui_export_writes_html_and_jsonl():
    """/export NAME.html and /export NAME.jsonl write the transcript into the
    session store, and /export before any turn reports nothing to export."""
    app = AgentApp(fake=True)
    async with app.run_test() as pilot:
        log = app.query_one("#log", VerticalScroll)
        app._command("/export")
        await pilot.pause()
        text = "\n".join(str(w.render()) for w in log.query(Static))
        assert "nothing to export yet" in text

        await pilot.press(*"export me", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        app._command("/export out.html")
        await pilot.pause()
        app._command("/export out.jsonl")
        await pilot.pause()

    store = sessions.store_dir()
    html = store / "out.html"
    jsonl = store / "out.jsonl"
    assert html.exists()
    assert "export me" in html.read_text(encoding="utf-8")  # query rendered into HTML
    assert jsonl.exists()
    recs = [json.loads(ln) for ln in jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(recs) == 1
    assert recs[0]["query"] == "export me"
    assert "FAKE-OK" in recs[0]["answer"]


async def test_tui_hotkeys_lists_every_shortcut():
    """/hotkeys prints the header plus every key/description from _HOTKEYS."""
    app = AgentApp(fake=True)
    async with app.run_test() as pilot:
        app._command("/hotkeys")
        await pilot.pause()
        log = app.query_one("#log", VerticalScroll)
        text = "\n".join(str(w.render()) for w in log.query(Static))
        assert "keyboard shortcuts:" in text
        for key, desc in _HOTKEYS:
            assert key in text and desc in text


async def test_tui_theme_command_cycles_and_logs():
    """/theme switches the active theme and logs the theme it landed on."""
    app = AgentApp(fake=True)
    async with app.run_test() as pilot:
        before = app.theme
        app._command("/theme")
        await pilot.pause()
        assert app.theme != before  # the theme actually changed
        log = app.query_one("#log", VerticalScroll)
        text = "\n".join(str(w.render()) for w in log.query(Static))
        assert f"theme: {app.theme}" in text


# -- adapter usage event ----------------------------------------------------

async def test_adapter_emits_single_zero_usage_before_final():
    """A fake turn yields exactly one usage event, all-zero, ahead of final."""
    events = [ev async for ev in run_turn("hi", "u1", fake=True)]
    usages = [ev for ev in events if ev.kind == "usage"]
    finals = [ev for ev in events if ev.kind == "final"]
    assert len(usages) == 1
    u = usages[0]
    assert (u.tokens_in, u.tokens_out, u.tokens_cache) == (0, 0, 0)  # fake => zero
    assert len(finals) == 1
    assert events.index(u) < events.index(finals[0])  # usage precedes final


async def test_adapter_run_turn_accepts_model_kwarg():
    """run_turn takes model= (threaded through to build_crew) and still runs."""
    events = [ev async for ev in run_turn("hi", "u2", fake=True, model="gpt-4o")]
    assert [ev for ev in events if ev.kind == "error"] == []
    finals = [ev for ev in events if ev.kind == "final"]
    assert len(finals) == 1 and "FAKE-OK" in finals[0].text


# -- thinking toggle (real, end-to-end) -------------------------------------


async def test_run_turn_think_false_emits_no_reasoning():
    """think=False suppresses reasoning events end-to-end. The fake crew's
    deterministic thought is emitted by the adapter, so with think=False there
    must be zero reasoning events — and the turn still completes with a final."""
    on = [ev async for ev in run_turn("hi", "think-on", fake=True, think=True)]
    off = [ev async for ev in run_turn("hi", "think-off", fake=True, think=False)]
    assert any(ev.kind == "reasoning" for ev in on)
    assert not any(ev.kind == "reasoning" for ev in off)
    assert any(ev.kind == "final" for ev in off)  # still completes


async def test_toggle_thinking_updates_footer_live():
    """/toggle_thinking flips the footer indicator immediately (before any new
    turn) and stops new reasoning panels from mounting."""
    app = AgentApp(fake=True)
    async with app.run_test() as pilot:
        assert _statusbar_plain(app).endswith("thinking on")
        box = app.query_one(CommandInput)
        box.value = "/toggle_thinking"
        await pilot.press("enter")
        await pilot.pause()
        assert app.show_thinking is False
        assert _statusbar_plain(app).endswith("thinking off")


async def test_no_thinking_app_starts_with_reasoning_off():
    """AgentApp(think=False) starts with the footer off and mounts no 💭 panel
    for a turn."""
    app = AgentApp(fake=True, think=False)
    async with app.run_test() as pilot:
        assert _statusbar_plain(app).endswith("thinking off")
        app.query_one(CommandInput).value = "hi"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        log = app.query_one("#log", VerticalScroll)
        assert not list(log.query(ThinkingPanel))


# -- live streaming + run duration ------------------------------------------


async def test_streamed_tokens_render_live_with_duration(monkeypatch):
    """token events stream into a single growing AgentMessageWidget, and the
    final event stamps a run duration on its header."""

    async def streaming(*args, **kwargs):
        yield AgentEvent("token", "Hello ")
        yield AgentEvent("token", "world")
        yield AgentEvent("usage", "", tokens_in=1, tokens_out=2)
        yield AgentEvent("final", "Hello world")

    monkeypatch.setattr("crewai_agent.tui.run_turn", streaming)
    app = AgentApp(fake=True)
    async with app.run_test() as pilot:
        app.query_one(CommandInput).value = "stream please"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        bubbles = list(app.query(AgentMessageWidget))
        assert len(bubbles) == 1                 # one bubble, not one-per-token
        assert bubbles[0].text == "Hello world"  # tokens accumulated live
        assert bubbles[0].duration is not None    # duration stamped at final


# -- regression: exit code propagation --------------------------------------


async def test_once_mode_error_propagates_nonzero_return_code(monkeypatch, tmp_path):
    """A --once run whose turn errors must exit non-zero. Regression: the exit
    code was passed positionally to App.exit(result, return_code=0), so it set
    result and left return_code=0, and main.py's `app.return_code` stayed 0."""
    monkeypatch.setenv("CREWAI_AGENT_SESSIONS_DIR", str(tmp_path))

    async def boom(*args, **kwargs):
        yield AgentEvent("error", "kaboom")

    monkeypatch.setattr("crewai_agent.tui.run_turn", boom)
    app = AgentApp(fake=True, once="trigger", session_id="once-err")
    async with app.run_test():
        await app.workers.wait_for_complete()
    assert app.return_code == 1
def test_memory_disabled_by_default(monkeypatch):
    """No MEMORY_BACKEND -> no long-term memory (session-only, hermetic)."""
    monkeypatch.delenv("MEMORY_BACKEND", raising=False)
    from crewai_agent.memory import get_memory

    assert get_memory() is None


def test_local_memory_recall_and_persist(monkeypatch, tmp_path):
    """The local backend persists a fact and recalls it by keyword overlap."""
    monkeypatch.setenv("MEMORY_BACKEND", "local")
    monkeypatch.setenv("MEMORY_DIR", str(tmp_path))
    monkeypatch.setenv("MEMORY_USER", "alice")
    from crewai_agent.memory import get_memory

    mem = get_memory()
    assert mem is not None
    mem.remember("My favorite color is teal", "Noted your favorite color.")
    assert any("teal" in h for h in mem.recall("what is my favorite color?"))
    assert mem.recall("unrelated stock market forecast") == []


async def test_run_turn_recalls_memory_across_sessions(monkeypatch, tmp_path):
    """Cross-session: a fact remembered in one session is recalled in another
    (memory is scoped by MEMORY_USER, not the session id)."""
    monkeypatch.setenv("MEMORY_BACKEND", "local")
    monkeypatch.setenv("MEMORY_DIR", str(tmp_path))
    monkeypatch.setenv("MEMORY_USER", "bob")
    from crewai_agent.adapter import run_turn

    async for _ in run_turn("Remember my project is codenamed Falcon", "sess-a", fake=True):
        pass
    events = [ev async for ev in run_turn("what is my project codename?", "sess-b", fake=True)]
    assert any(ev.kind == "status" and "recalled" in ev.text for ev in events)
    assert any(ev.kind == "final" for ev in events)


def test_memory_dir_expanduser(monkeypatch, tmp_path):
    """A MEMORY_DIR with a leading ~ resolves under the home dir, not a literal
    './~' folder in the CWD (regression: expanduser was missing)."""
    from crewai_agent.memory import get_memory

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
    from crewai_agent.memory import get_memory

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
    from crewai_agent.adapter import run_turn

    events = [ev async for ev in run_turn("hello", "sess-corrupt", fake=True)]
    assert any(ev.kind == "final" for ev in events)
    assert not any(ev.kind == "error" for ev in events)


def test_safe_id_blocks_traversal_and_caps_length(tmp_path, monkeypatch):
    """A session id becomes a filename, and it is user input.

    It must not escape the store dir, and it must not be long enough to raise
    OSError on write — that error would land after the model call was billed
    but before the answer was printed.
    """
    from crewai_agent import sessions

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

