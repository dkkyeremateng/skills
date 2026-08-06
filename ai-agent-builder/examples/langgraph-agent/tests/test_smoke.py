"""Offline smoke tests — no network, no API keys required."""

import json
import time
from typing import Any, cast

from rich.text import Text
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import Input, OptionList, Static
from textual.worker import Worker

from langgraph_agent import sessions
from langgraph_agent.adapter import run_turn
from langgraph_agent.events import AgentEvent
from langgraph_agent.graph import build_graph
from langgraph_agent.tui import (
    AgentApp,
    AgentMessageWidget,
    CommandInput,
    ModelScreen,
    ProcessingWidget,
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


def _log_text(app) -> str:
    """The activity log rendered as one plain string (no config bar).

    AgentMessageWidget is a Static subclass whose renderable is a rich Group
    (no ``.plain``/``.visual.plain``), so scrape its ``.text`` directly instead
    of stringifying the Group; every other Static (including the user echo's
    ``.user-bubble`` child) renders to a plain string.
    """
    log = app.query_one("#log", VerticalScroll)
    parts = []
    for w in log.query(Static):
        if isinstance(w, AgentMessageWidget):
            parts.append(w.text)
        else:
            parts.append(str(w.render()))
    return "\n".join(parts)


def _statusbar_text(app) -> str:
    """Plain text of the status bar, whose renderable is always a rich Text."""
    r = app.query_one("#statusbar", Static).render()
    return r.plain if isinstance(r, Text) else str(r)


async def test_adapter_round_trip():
    """run_turn in fake mode yields exactly one final (FAKE-OK), no errors."""
    events = [ev async for ev in run_turn("hi", "t1", fake=True)]
    finals = [ev for ev in events if ev.kind == "final"]
    errors = [ev for ev in events if ev.kind == "error"]
    assert len(finals) == 1
    assert "FAKE-OK" in finals[0].text
    assert not errors


def _scripted_tool_graph():
    """A deterministic tool-calling graph shaped like the real ReAct agent:
    model announces a tool call, the tool node answers with a ToolMessage,
    the model replies. Lets us verify the tool-event pipeline offline."""

    def model(state: MessagesState):
        if any(isinstance(m, ToolMessage) for m in state["messages"]):
            return {"messages": [AIMessage(content="counted 2 words")]}
        return {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "word_count",
                            "args": {"text": "hi there"},
                            "id": "call_1",
                        }
                    ],
                )
            ]
        }

    def tools(state: MessagesState):
        return {
            "messages": [
                ToolMessage(content="2", tool_call_id=tc["id"], name=tc["name"])
                for tc in cast(AIMessage, state["messages"][-1]).tool_calls
            ]
        }

    g = StateGraph(MessagesState)
    g.add_node("model", model)
    g.add_node("tools", tools)
    g.add_edge(START, "model")
    g.add_conditional_edges(
        "model",
        lambda state: "tools" if cast(AIMessage, state["messages"][-1]).tool_calls else END,
    )
    g.add_edge("tools", "model")
    return g.compile()


async def test_stream_events_pair_tool_start_and_end():
    """The real-mode streaming loop turns AIMessage.tool_calls into a
    tool_start and the matching ToolMessage into the paired tool_end."""
    from langgraph_agent.adapter import _stream_events

    graph = _scripted_tool_graph()
    inputs = {"messages": [{"role": "user", "content": "count these"}]}
    events = [ev async for ev in _stream_events(graph, inputs, {})]

    starts = [ev for ev in events if ev.kind == "tool_start"]
    ends = [ev for ev in events if ev.kind == "tool_end"]
    assert len(starts) == 1
    assert len(ends) == 1
    assert starts[0].tool == ends[0].tool == "word_count"
    assert starts[0].call_id == ends[0].call_id == "call_1"
    assert "hi there" in starts[0].detail  # args JSON snippet
    assert ends[0].detail == "2"  # result snippet
    assert ends[0].ok
    assert ends[0].duration >= 0.0
    assert events.index(starts[0]) < events.index(ends[0])


async def test_tui_round_trip(monkeypatch, tmp_path):
    """Typing a message into the TUI mounts the user's chat bubble and the
    agent's reply bubble in #log, and the config bar reports FAKE mode. (The
    fake graph is a single node with no tools, so no ToolPanel appears — the
    bubble widgets are the contract here; the tool pipeline is covered above.)"""
    monkeypatch.setenv("LANGGRAPH_AGENT_SESSIONS_DIR", str(tmp_path))

    app = AgentApp(fake=True, session_id="tui-test")
    async with app.run_test() as pilot:
        assert "FAKE" in str(app.query_one("#config", Static).render())
        app.query_one(Input).value = "hello tui"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert app.query(UserMessageWidget).last()._query == "hello tui"
        assert "FAKE-OK" in app.query(AgentMessageWidget).last().text


async def test_checkpointer_accumulates_history():
    """Framework wiring: MemorySaver keeps per-thread state across invokes."""
    graph = build_graph(fake=True)
    config = {"configurable": {"thread_id": "wiring"}}
    await cast(Any, graph).ainvoke(
        {"messages": [{"role": "user", "content": "first"}]}, config
    )
    await cast(Any, graph).ainvoke(
        {"messages": [{"role": "user", "content": "second"}]}, config
    )
    messages = cast(Any, graph).get_state(config).values["messages"]
    assert len(messages) > 2  # second invoke saw accumulated history
    assert len(messages) == 4  # 2 user + 2 ai messages checkpointed


async def test_tui_command_palette(monkeypatch, tmp_path):
    """Typing "/" opens the docked #command-list listing every command; "/c"
    narrows and Tab fills the highlighted "/clear"; Enter runs it, collapsing a
    populated log back to just the ready line. A non-slash prefix never opens
    the palette."""
    monkeypatch.setenv("LANGGRAPH_AGENT_SESSIONS_DIR", str(tmp_path))

    app = AgentApp(fake=True, session_id="palette")
    async with app.run_test() as pilot:
        box = app.query_one(CommandInput)
        palette = app.query_one("#command-list", OptionList)
        log = app.query_one("#log", VerticalScroll)

        # A completed turn leaves the log populated (something worth clearing).
        box.value = "hello"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert len(list(log.query(Static))) > 1

        # "/" opens the palette with one option per command.
        box.focus()
        await pilot.press("slash")
        await pilot.pause()
        assert palette.display
        assert palette.option_count == len(_COMMANDS)

        # "/c" narrows to /clear (highlighted 0); Tab fills it into the input.
        await pilot.press("c")
        await pilot.pause()
        await pilot.press("tab")
        assert box.value == "/clear"

        # Enter runs /clear → the log collapses to a single ready line.
        await pilot.press("enter")
        await pilot.pause()
        lines = [str(w.render()) for w in log.query(Static)]
        assert lines == [_READY]

        # Negative: a non-slash prefix leaves the palette hidden.
        await pilot.press(*"hi")
        await pilot.pause()
        assert not palette.display


async def test_tui_history_recall(monkeypatch, tmp_path):
    """With the palette closed, ↑ recalls the last submitted prompt into the
    (cleared) input."""
    monkeypatch.setenv("LANGGRAPH_AGENT_SESSIONS_DIR", str(tmp_path))

    app = AgentApp(fake=True, session_id="history")
    async with app.run_test() as pilot:
        box = app.query_one(CommandInput)
        box.value = "recall me later"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert box.value == ""  # input clears on submit

        box.focus()
        await pilot.press("up")
        await pilot.pause()
        assert box.value == "recall me later"


async def test_tui_reasoning_panel_and_toggle(monkeypatch, tmp_path):
    """A fake run mounts a collapsed 💭 ThinkingPanel; after /toggle_thinking
    turns reasoning off, the next run mounts no new panel."""
    monkeypatch.setenv("LANGGRAPH_AGENT_SESSIONS_DIR", str(tmp_path))

    app = AgentApp(fake=True, session_id="thinking")
    async with app.run_test() as pilot:
        box = app.query_one(CommandInput)
        log = app.query_one("#log", VerticalScroll)

        box.value = "think it over"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        panels = list(log.query(ThinkingPanel))
        assert len(panels) == 1
        assert "💭" in panels[0].title

        # Hide reasoning, then run again — no additional panel appears.
        box.focus()
        box.value = "/toggle_thinking"
        await pilot.press("enter")
        await pilot.pause()
        assert app.show_thinking is False
        before = len(list(log.query(ThinkingPanel)))

        box.value = "and again"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert len(list(log.query(ThinkingPanel))) == before


async def test_tui_help_lists_every_command(monkeypatch, tmp_path):
    """/help prints every command name and its description from _COMMANDS."""
    monkeypatch.setenv("LANGGRAPH_AGENT_SESSIONS_DIR", str(tmp_path))

    app = AgentApp(fake=True, session_id="help")
    async with app.run_test() as pilot:
        box = app.query_one(CommandInput)
        box.value = "/help"
        await pilot.press("enter")
        await pilot.pause()
        text = _log_text(app)
        for cmd, desc in _COMMANDS:
            assert cmd in text
            assert desc in text


async def test_tui_config_shows_configured_model(monkeypatch, tmp_path):
    """/config surfaces the model the environment configured (not a default)."""
    monkeypatch.setenv("LANGGRAPH_AGENT_SESSIONS_DIR", str(tmp_path))
    monkeypatch.setenv("OPENAI_MODEL", "sentinel-model-x7")

    # Live mode reflects the configured model; /config only reads config and
    # never contacts a model, so it stays offline. (Fake mode deliberately
    # reports the "scripted-fake" marker instead — covered elsewhere.)
    app = AgentApp(fake=False, session_id="config")
    async with app.run_test() as pilot:
        box = app.query_one(CommandInput)
        box.value = "/config"
        await pilot.press("enter")
        await pilot.pause()
        # The model appears in the log only because /config printed it.
        assert "sentinel-model-x7" in _log_text(app)


async def test_tui_new_conversation_resets(monkeypatch, tmp_path):
    """/new switches to a fresh session id and clears the previous turn's log
    down to the new-conversation notice and the ready line."""
    monkeypatch.setenv("LANGGRAPH_AGENT_SESSIONS_DIR", str(tmp_path))

    app = AgentApp(fake=True, session_id="original-sess")
    async with app.run_test() as pilot:
        box = app.query_one(CommandInput)
        log = app.query_one("#log", VerticalScroll)

        box.value = "leave a trace"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert "FAKE-OK" in _log_text(app)
        old_id = app.session_id

        box.focus()
        box.value = "/new"
        await pilot.press("enter")
        await pilot.pause()
        assert app.session_id != old_id  # fresh conversation id
        lines = [str(w.render()) for w in log.query(Static)]
        assert _READY in lines
        assert any("new conversation" in ln for ln in lines)
        assert not any("FAKE-OK" in ln for ln in lines)  # prior turn cleared


async def test_tui_transcript_persists_and_resume_replays(monkeypatch, tmp_path):
    """A completed turn is persisted to the session store; /sessions lists it
    and /resume NAME clears the view and replays that session's transcript."""
    monkeypatch.setenv("LANGGRAPH_AGENT_SESSIONS_DIR", str(tmp_path))

    app = AgentApp(fake=True, session_id="alpha")
    async with app.run_test() as pilot:
        box = app.query_one(CommandInput)
        log = app.query_one("#log", VerticalScroll)

        box.value = "remember alpha"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()

        # The turn was persisted to the tmp store for this session id.
        turns = sessions.read_transcript("alpha")
        assert len(turns) == 1
        assert turns[0]["query"] == "remember alpha"
        assert "FAKE-OK" in turns[0]["answer"]

        # /sessions lists the saved session by name.
        box.focus()
        box.value = "/sessions"
        await pilot.press("enter")
        await pilot.pause()
        assert "alpha" in _log_text(app)

        # A separate pre-saved session replays on /resume, replacing the view.
        sessions.log_turn("beta", "hello from beta", "beta answer 42")
        box.focus()
        box.value = "/resume beta"
        await pilot.press("enter")
        await pilot.pause()
        assert app.session_id == "beta"
        replay = _log_text(app)
        assert "hello from beta" in replay  # replayed query
        assert "beta answer 42" in replay  # replayed answer
        assert "remember alpha" not in replay  # old session's log was cleared

# ===========================================================================
# New TUI console features
# ===========================================================================


# -- pure helpers -----------------------------------------------------------


def test_format_duration_switches_to_minutes_over_60s():
    """Under a minute stays in seconds; 60s and over switches to minutes+seconds.
    ``precise=False`` drops the decimal for live tick timers."""
    from langgraph_agent.events import format_duration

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
    monkeypatch.setenv("LANGGRAPH_AGENT_SESSIONS_DIR", str(tmp_path))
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
    monkeypatch.setenv("LANGGRAPH_AGENT_SESSIONS_DIR", str(tmp_path))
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
    monkeypatch.setenv("LANGGRAPH_AGENT_SESSIONS_DIR", str(tmp_path))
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


def test_context_pct_uses_model_window_and_clamps():
    """_context_pct scales tokens against the model's context window, matching
    a known model by prefix, falling back to 128k for unknown models, and
    clamping to 100."""
    # gpt-4o has a 128k window: 64k prompt tokens is exactly half.
    assert _context_pct("gpt-4o", 64_000) == 50
    # a variant id still matches its family window by prefix.
    assert _context_pct("gpt-4o-mini", 128_000) == 100
    # a smaller-window model reaches 100% far sooner.
    assert _context_pct("gpt-3.5-turbo", 16_385) == 100
    # a 200k-window model: 100k tokens is half.
    assert _context_pct("o1", 100_000) == 50
    # ...but the o1-mini/o1-preview exceptions are 128k, and their more specific
    # table entries win over the "o1" prefix (100k/128k = 78%).
    assert _context_pct("o1-preview", 100_000) == 78
    assert _context_pct("o1-mini", 100_000) == 78
    # unknown model falls back to the 128k window (32k/128k = 25%),
    # NOT to gpt-3.5's 16k window (which would clamp to 100).
    assert _context_pct("mystery-model-9000", 32_000) == 25
    # over the window clamps to 100, never above.
    assert _context_pct("gpt-4o", 500_000) == 100


def test_footer_line_exact_rendering():
    """_footer_line renders model · provider · [ctx N% ·] in/out tok [· cache N],
    including the segments only when they carry information. Uses an unpriced
    model so no cost segment appears (cost is covered separately)."""
    m = "local-model"  # not in _MODEL_PRICING → no $cost segment
    base = _footer_line(m, "openai", 10, 20)
    assert base.plain == "local-model · openai · in 10 / out 20 tok"

    with_ctx = _footer_line(m, "openai", 10, 20, 0, 50)
    assert with_ctx.plain == "local-model · openai · ctx 50% of 128k · in 10 / out 20 tok"

    with_cache = _footer_line(m, "openai", 10, 20, 5)
    assert with_cache.plain == "local-model · openai · in 10 / out 20 tok · cache 5"

    full = _footer_line(m, "openai", 10, 20, 5, 50)
    assert full.plain == "local-model · openai · ctx 50% of 128k · in 10 / out 20 tok · cache 5"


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
    from langgraph_agent.tui import _cost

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


def test_model_provider_fake_is_offline_scripted():
    """In fake mode _model_provider always reports the offline scripted marker,
    ignoring any override."""
    assert _model_provider(True) == ("scripted-fake", "offline")
    assert _model_provider(True, "gpt-4o") == ("scripted-fake", "offline")


def test_model_provider_override_beats_env(monkeypatch):
    """A live-mode override wins over the environment model; with no override
    the environment model is used."""
    monkeypatch.setenv("OPENAI_MODEL", "env-model")
    assert _model_provider(False, "override-model")[0] == "override-model"
    assert _model_provider(False)[0] == "env-model"


# -- status bar -------------------------------------------------------------


async def test_statusbar_reports_model_and_zero_tokens_after_turn(monkeypatch, tmp_path):
    """After one fake turn the status bar shows the model, provider, and the
    all-zero fake-mode token counts (ctx segment dropped once idle)."""
    monkeypatch.setenv("LANGGRAPH_AGENT_SESSIONS_DIR", str(tmp_path))
    app = AgentApp(fake=True, session_id="statusbar")
    async with app.run_test() as pilot:
        app.query_one(CommandInput).value = "hi there"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert _statusbar_text(app) == "scripted-fake · offline · in 0 / out 0 tok · thinking on"


async def test_statusbar_shows_spinner_and_elapsed_while_busy(monkeypatch, tmp_path):
    """While busy, _render_statusbar appends a spinner glyph and the elapsed
    'working Ns' since the turn started."""
    monkeypatch.setenv("LANGGRAPH_AGENT_SESSIONS_DIR", str(tmp_path))
    app = AgentApp(fake=True, session_id="busy")
    async with app.run_test() as pilot:
        app._busy = True
        app._turn_started = time.time() - 3
        app._render_statusbar()
        text = _statusbar_text(app)
        assert "working 3s" in text
        assert _SPINNER[app._spin % len(_SPINNER)] in text


# -- message queue ----------------------------------------------------------


async def test_busy_submit_enqueues_instead_of_starting(monkeypatch, tmp_path):
    """Submitting a query while a turn is running enqueues it (growing _queue,
    logging a 'queued' line, showing 'N queued' in the bar) instead of starting
    a new turn."""
    monkeypatch.setenv("LANGGRAPH_AGENT_SESSIONS_DIR", str(tmp_path))
    app = AgentApp(fake=True, session_id="queue")
    async with app.run_test() as pilot:
        app._busy = True  # a turn is (notionally) already running
        box = app.query_one(CommandInput)
        box.value = "second question"
        await pilot.press("enter")
        await pilot.pause()
        assert app._queue == ["second question"]
        text = _log_text(app)
        assert "queued" in text
        assert "second question" in text
        assert "FAKE-OK" not in text  # no turn actually started
        assert "1 queued" in _statusbar_text(app)


# -- cancel -----------------------------------------------------------------


class _RecordingWorker:
    """Stand-in for a running turn worker that records .cancel() calls."""

    def __init__(self) -> None:
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True


async def test_cancel_turn_cancels_worker_and_logs(monkeypatch, tmp_path):
    """Esc while busy cancels the running worker and logs a cancelled line."""
    monkeypatch.setenv("LANGGRAPH_AGENT_SESSIONS_DIR", str(tmp_path))
    app = AgentApp(fake=True, session_id="cancel")
    async with app.run_test() as pilot:
        worker = _RecordingWorker()
        app._busy = True
        app._turn_worker = cast(Worker, worker)
        app.action_cancel_turn()
        await pilot.pause()
        assert worker.cancelled is True
        assert "cancelled" in _log_text(app)


async def test_cancel_turn_is_noop_when_idle(monkeypatch, tmp_path):
    """With no turn running, cancel does nothing — neither cancels a worker nor
    logs a cancelled line."""
    monkeypatch.setenv("LANGGRAPH_AGENT_SESSIONS_DIR", str(tmp_path))
    app = AgentApp(fake=True, session_id="cancel-idle")
    async with app.run_test() as pilot:
        worker = _RecordingWorker()
        app._busy = False
        app._turn_worker = cast(Worker, worker)
        app.action_cancel_turn()
        await pilot.pause()
        assert worker.cancelled is False
        assert "cancelled" not in _log_text(app)


# -- collapse toggles -------------------------------------------------------


async def test_toggle_collapse_flips_tool_and_thinking_panels(monkeypatch, tmp_path):
    """Ctrl+O / Ctrl+T actions flip the collapsed state of every tool /
    thinking panel independently."""
    monkeypatch.setenv("LANGGRAPH_AGENT_SESSIONS_DIR", str(tmp_path))
    app = AgentApp(fake=True, session_id="collapse")
    async with app.run_test() as pilot:
        tool = ToolPanel(
            AgentEvent(
                "tool_start", "Agent · word_count", tool="word_count",
                detail="{}", call_id="c1",
            )
        )
        think = ThinkingPanel(AgentEvent("reasoning", "pondering", agent="Agent"))
        log = app.query_one("#log", VerticalScroll)
        await log.mount(tool)
        await log.mount(think)
        await pilot.pause()
        assert tool.collapsed is True and think.collapsed is True

        # Toggling tools expands tool panels but leaves thinking untouched.
        app.action_toggle_tools()
        await pilot.pause()
        assert tool.collapsed is False
        assert think.collapsed is True

        # Toggling thinking expands thinking panels.
        app.action_toggle_thinking_collapse()
        await pilot.pause()
        assert think.collapsed is False

        # Toggling tools again collapses them back.
        app.action_toggle_tools()
        await pilot.pause()
        assert tool.collapsed is True


# -- /model modal -----------------------------------------------------------


async def test_model_command_opens_modal_and_sets_override(monkeypatch, tmp_path):
    """/model with no arg opens the ModelScreen picker; typing a name + Enter
    dismisses it and sets model_override."""
    monkeypatch.setenv("LANGGRAPH_AGENT_SESSIONS_DIR", str(tmp_path))
    app = AgentApp(fake=True, session_id="model-modal")
    async with app.run_test() as pilot:
        box = app.query_one(CommandInput)
        box.value = "/model"
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, ModelScreen)

        modal_input = app.screen.query_one("#modal-input", Input)
        modal_input.value = "gpt-4o-custom"
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert not isinstance(app.screen, ModelScreen)  # dismissed
        assert app.model_override == "gpt-4o-custom"


async def test_model_command_with_arg_sets_override_directly(monkeypatch, tmp_path):
    """/model NAME sets model_override without opening the picker."""
    monkeypatch.setenv("LANGGRAPH_AGENT_SESSIONS_DIR", str(tmp_path))
    app = AgentApp(fake=True, session_id="model-arg")
    async with app.run_test() as pilot:
        box = app.query_one(CommandInput)
        box.value = "/model gpt-4o-direct"
        await pilot.press("enter")
        await pilot.pause()
        assert app.model_override == "gpt-4o-direct"
        assert not isinstance(app.screen, ModelScreen)  # no picker needed
        assert "gpt-4o-direct" in _log_text(app)


# -- /resume modal ----------------------------------------------------------


async def test_resume_without_arg_opens_picker_escape_dismisses(monkeypatch, tmp_path):
    """With a saved session present, /resume (no arg) opens the SelectScreen
    picker; Escape dismisses it without switching sessions."""
    monkeypatch.setenv("LANGGRAPH_AGENT_SESSIONS_DIR", str(tmp_path))
    sessions.log_turn("saved-one", "hello saved", "saved answer")
    app = AgentApp(fake=True, session_id="resume-modal")
    async with app.run_test() as pilot:
        box = app.query_one(CommandInput)
        box.value = "/resume"
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, SelectScreen)

        await pilot.press("escape")
        await pilot.pause()
        assert not isinstance(app.screen, SelectScreen)  # dismissed
        assert app.session_id == "resume-modal"          # unchanged on cancel


# -- /copy /export /hotkeys /theme ------------------------------------------


async def test_copy_reports_no_answer_then_copies_after_turn(monkeypatch, tmp_path):
    """/copy with no answer yet reports there is nothing to copy; after a turn
    it copies the last answer and says so."""
    monkeypatch.setenv("LANGGRAPH_AGENT_SESSIONS_DIR", str(tmp_path))
    app = AgentApp(fake=True, session_id="copy")
    async with app.run_test() as pilot:
        box = app.query_one(CommandInput)
        box.value = "/copy"
        await pilot.press("enter")
        await pilot.pause()
        assert "nothing to copy yet" in _log_text(app)

        box.value = "give me an answer"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        box.value = "/copy"
        await pilot.press("enter")
        await pilot.pause()
        assert "copied last answer to the clipboard" in _log_text(app)


async def test_export_writes_html_and_jsonl_to_store(monkeypatch, tmp_path):
    """/export NAME.html and /export NAME.jsonl write the transcript to the
    session store, serializing the turn's query and answer."""
    monkeypatch.setenv("LANGGRAPH_AGENT_SESSIONS_DIR", str(tmp_path))
    app = AgentApp(fake=True, session_id="export")
    async with app.run_test() as pilot:
        box = app.query_one(CommandInput)
        box.value = "capture this turn"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()

        box.value = "/export out.html"
        await pilot.press("enter")
        await pilot.pause()
        html_path = tmp_path / "out.html"
        assert html_path.exists()
        html = html_path.read_text(encoding="utf-8")
        assert "capture this turn" in html  # query serialized
        assert "FAKE-OK" in html             # answer serialized

        box.value = "/export dump.jsonl"
        await pilot.press("enter")
        await pilot.pause()
        jsonl_path = tmp_path / "dump.jsonl"
        assert jsonl_path.exists()
        rows = [
            json.loads(ln)
            for ln in jsonl_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        assert len(rows) == 1
        assert rows[0]["query"] == "capture this turn"
        assert "FAKE-OK" in rows[0]["answer"]


async def test_hotkeys_lists_every_shortcut(monkeypatch, tmp_path):
    """/hotkeys prints every key and description from _HOTKEYS."""
    monkeypatch.setenv("LANGGRAPH_AGENT_SESSIONS_DIR", str(tmp_path))
    app = AgentApp(fake=True, session_id="hotkeys")
    async with app.run_test() as pilot:
        box = app.query_one(CommandInput)
        box.value = "/hotkeys"
        await pilot.press("enter")
        await pilot.pause()
        text = _log_text(app)
        for key, desc in _HOTKEYS:
            assert key in text
            assert desc in text


async def test_theme_command_switches_theme(monkeypatch, tmp_path):
    """/theme changes the active theme and reports the new one."""
    monkeypatch.setenv("LANGGRAPH_AGENT_SESSIONS_DIR", str(tmp_path))
    app = AgentApp(fake=True, session_id="theme")
    async with app.run_test() as pilot:
        box = app.query_one(CommandInput)
        before = app.theme
        box.value = "/theme"
        await pilot.press("enter")
        await pilot.pause()
        assert app.theme != before          # a real theme transition
        assert "theme:" in _log_text(app)    # and it reports the new theme


# -- adapter usage event ----------------------------------------------------


async def test_adapter_emits_single_zero_usage_before_final():
    """In fake mode run_turn emits exactly one all-zero usage event, and it is
    the event immediately before the single final."""
    events = [ev async for ev in run_turn("hi", "usage-sess", fake=True)]
    usage = [ev for ev in events if ev.kind == "usage"]
    assert len(usage) == 1
    assert (usage[0].tokens_in, usage[0].tokens_out, usage[0].tokens_cache) == (0, 0, 0)
    assert events[-1].kind == "final"
    assert events[-2].kind == "usage"


async def test_run_turn_accepts_model_kwarg():
    """run_turn accepts a model= override and still produces the fake answer."""
    events = [
        ev async for ev in run_turn("hi", "model-kwarg", fake=True, model="gpt-4o")
    ]
    finals = [ev for ev in events if ev.kind == "final"]
    errors = [ev for ev in events if ev.kind == "error"]
    assert len(finals) == 1
    assert "FAKE-OK" in finals[0].text
    assert not errors


async def test_compact_session_shrinks_and_reseeds():
    """compact_session summarizes older turns and rewrites the thread: the message
    count drops, a summary seed leads the history, and the kept tail starts on a
    user message (never a dangling tool result)."""
    from langchain_core.messages import HumanMessage

    from langgraph_agent.adapter import _graph_for, compact_session

    sid = "compact-e2e"
    for msg in ("hi", "one", "two", "three"):
        async for _ in run_turn(msg, sid, fake=True):
            pass
    graph = _graph_for(sid, True, None, True)
    cfg = {"configurable": {"thread_id": sid}}
    before = len((await graph.aget_state(cfg)).values["messages"])

    res = await compact_session(sid, fake=True)
    assert res["removed"] > 0
    after_msgs = (await graph.aget_state(cfg)).values["messages"]
    assert len(after_msgs) < before
    assert res["summary"] in after_msgs[0].content   # summary seeds the thread
    assert isinstance(after_msgs[1], HumanMessage)    # tail begins on a user msg


async def test_compact_session_noop_on_short_history():
    """With too little history to compact, compact_session is a no-op (removed==0)."""
    from langgraph_agent.adapter import compact_session

    sid = "compact-noop"
    async for _ in run_turn("hi", sid, fake=True):
        pass
    res = await compact_session(sid, fake=True)
    assert res["removed"] == 0


async def test_run_turn_auto_compacts_over_threshold(monkeypatch):
    """AGENT_AUTO_COMPACT makes run_turn compact *before* a turn once the prior
    turn's input reached the configured fraction of the context window — so any
    non-TUI caller (headless, eval, service) gets bounded context. Off by default."""
    from langgraph_agent import adapter
    from langgraph_agent.pricing import context_cap

    sid = "auto-compact"
    for m in ("hi", "one", "two", "three"):
        async for _ in run_turn(m, sid, fake=True):
            pass
    monkeypatch.delenv("AGENT_AUTO_COMPACT", raising=False)
    adapter._last_input[sid] = 10_000_000
    off = [ev async for ev in run_turn("x", sid, fake=True) if ev.kind == "status"]
    assert not any("auto-compacted" in ev.text for ev in off)

    monkeypatch.setenv("AGENT_AUTO_COMPACT", "0.85")
    adapter._last_input[sid] = int(context_cap("gpt-4.1-mini") * 0.9)
    on = [ev async for ev in run_turn("y", sid, fake=True) if ev.kind == "status"]
    assert any("auto-compacted" in ev.text for ev in on)


# -- thinking toggle (real, end-to-end) -------------------------------------


async def test_run_turn_think_false_emits_no_reasoning():
    """think=False suppresses reasoning events end-to-end (the fake graph omits
    reasoning_content and the adapter drops any that slip through)."""
    on = [ev async for ev in run_turn("hi", "think-on", fake=True, think=True)]
    off = [ev async for ev in run_turn("hi", "think-off", fake=True, think=False)]
    assert any(ev.kind == "reasoning" for ev in on)
    assert not any(ev.kind == "reasoning" for ev in off)
    assert any(ev.kind == "final" for ev in off)  # still completes


async def test_toggle_thinking_updates_footer_live(monkeypatch, tmp_path):
    """/toggle_thinking flips the footer indicator immediately (before any new
    turn) and stops new reasoning panels from mounting."""
    monkeypatch.setenv("LANGGRAPH_AGENT_SESSIONS_DIR", str(tmp_path))
    app = AgentApp(fake=True, session_id="footer-think")
    async with app.run_test() as pilot:
        assert _statusbar_text(app).endswith("thinking on")
        box = app.query_one(CommandInput)
        box.value = "/toggle_thinking"
        await pilot.press("enter")
        await pilot.pause()
        assert app.show_thinking is False
        assert _statusbar_text(app).endswith("thinking off")


async def test_no_thinking_app_starts_with_reasoning_off(monkeypatch, tmp_path):
    """AgentApp(think=False) starts with the footer off and mounts no 💭 panel
    for a turn."""
    monkeypatch.setenv("LANGGRAPH_AGENT_SESSIONS_DIR", str(tmp_path))
    app = AgentApp(fake=True, session_id="no-think", think=False)
    async with app.run_test() as pilot:
        assert _statusbar_text(app).endswith("thinking off")
        app.query_one(CommandInput).value = "hi"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        log = app.query_one("#log", VerticalScroll)
        assert not list(log.query(ThinkingPanel))


# -- live streaming + run duration ------------------------------------------


async def test_streamed_tokens_render_live_with_duration(monkeypatch, tmp_path):
    """token events stream into a single growing AgentMessageWidget, and the
    final event stamps a run duration on its header."""
    monkeypatch.setenv("LANGGRAPH_AGENT_SESSIONS_DIR", str(tmp_path))

    async def streaming(*args, **kwargs):
        yield AgentEvent("token", "Hello ")
        yield AgentEvent("token", "world")
        yield AgentEvent("usage", "", tokens_in=1, tokens_out=2)
        yield AgentEvent("final", "Hello world")

    monkeypatch.setattr("langgraph_agent.tui.run_turn", streaming)
    app = AgentApp(fake=True, session_id="stream")
    async with app.run_test() as pilot:
        app.query_one(CommandInput).value = "stream please"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        bubbles = list(app.query(AgentMessageWidget))
        assert len(bubbles) == 1                 # one bubble, not one-per-token
        assert bubbles[0].text == "Hello world"  # tokens accumulated live
        assert bubbles[0].duration is not None    # duration stamped at final


async def test_working_indicator_re_armed_between_tool_and_answer(monkeypatch, tmp_path):
    """A working spinner must be visible whenever the agent is busy — including
    the gap between a finished tool call and the next output — and must not
    linger once the turn completes."""
    import asyncio

    monkeypatch.setenv("LANGGRAPH_AGENT_SESSIONS_DIR", str(tmp_path))
    gate = asyncio.Event()

    async def streaming(*args, **kwargs):
        yield AgentEvent("tool_start", "Agent · read_source", tool="read_source",
                         detail="{}", call_id="c1")
        yield AgentEvent("tool_end", "Agent · read_source", tool="read_source",
                         detail="ok", call_id="c1", ok=True, duration=0.1)
        await gate.wait()  # agent is "working" on the next step here
        yield AgentEvent("usage", "", tokens_in=1, tokens_out=1)
        yield AgentEvent("final", "the review")

    monkeypatch.setattr("langgraph_agent.tui.run_turn", streaming)
    app = AgentApp(fake=True, session_id="working")
    async with app.run_test() as pilot:
        app.query_one(CommandInput).value = "review"
        await pilot.press("enter")
        # Advance until the worker suspends at the gate (tool done, spinner re-armed).
        for _ in range(40):
            await pilot.pause()
            if list(app.query(ToolPanel)) and list(app.query(ProcessingWidget)):
                break
        assert app._busy
        assert len(list(app.query(ToolPanel))) == 1        # the tool finished
        assert len(list(app.query(ProcessingWidget))) == 1  # spinner re-armed in the gap

        gate.set()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert not app._busy
        assert list(app.query(ProcessingWidget)) == []      # no lingering spinner
        assert any(w.text == "the review" for w in app.query(AgentMessageWidget))


async def test_tool_panels_stay_above_post_tool_answer(monkeypatch, tmp_path):
    """Chronology regression: text streamed before a tool call stays in a bubble
    ABOVE the tool panel, and text streamed after it starts a NEW bubble BELOW —
    the post-tool answer must not float to the top by reusing the pre-tool
    bubble, and final must not duplicate the pre-tool text into the last bubble."""
    monkeypatch.setenv("LANGGRAPH_AGENT_SESSIONS_DIR", str(tmp_path))

    async def streaming(*args, **kwargs):
        yield AgentEvent("token", "reading files ")
        yield AgentEvent("tool_start", "Agent · read_source", tool="read_source",
                         detail="{}", call_id="c1")
        yield AgentEvent("tool_end", "Agent · read_source", tool="read_source",
                         detail="ok", call_id="c1", ok=True, duration=0.4)
        yield AgentEvent("token", "the review")
        yield AgentEvent("usage", "", tokens_in=1, tokens_out=2)
        yield AgentEvent("final", "reading files the review")  # full concatenation

    monkeypatch.setattr("langgraph_agent.tui.run_turn", streaming)
    app = AgentApp(fake=True, session_id="order")
    async with app.run_test() as pilot:
        app.query_one(CommandInput).value = "review"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        log = app.query_one("#log", VerticalScroll)
        ordered = [w for w in log.children if isinstance(w, (AgentMessageWidget, ToolPanel))]
        assert [type(w).__name__ for w in ordered] == [
            "AgentMessageWidget", "ToolPanel", "AgentMessageWidget",
        ]  # pre-tool text, then the panel, then the post-tool answer — in order
        assert ordered[0].text == "reading files "  # pre-tool bubble stays above
        assert ordered[2].text == "the review"       # post-tool answer, not duplicated
        assert ordered[2].duration is not None        # duration stamped on final


# -- regression: exit code + env resolution ---------------------------------


async def test_once_mode_error_propagates_nonzero_return_code(monkeypatch, tmp_path):
    """A --once run whose turn errors must exit non-zero. Regression: the exit
    code was passed positionally to App.exit(result, return_code=0), so it set
    result and left return_code=0, and main.py's `app.return_code` stayed 0."""
    monkeypatch.setenv("LANGGRAPH_AGENT_SESSIONS_DIR", str(tmp_path))

    async def boom(*args, **kwargs):
        yield AgentEvent("error", "kaboom")

    monkeypatch.setattr("langgraph_agent.tui.run_turn", boom)
    app = AgentApp(fake=True, once="trigger", session_id="once-err")
    async with app.run_test():
        await app.workers.wait_for_complete()
    assert app.return_code == 1


def test_empty_model_env_falls_back_to_default(monkeypatch):
    """An empty OPENAI_MODEL (exactly what .env.example ships) must still
    resolve to the default, not "". Regression: .get(key, default) only fills
    the default when the key is absent, but dotenv loads a blank line as ""."""
    monkeypatch.setenv("OPENAI_MODEL", "")
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    captured: dict = {}

    class _FakeChat:
        def __init__(self, **kw):
            captured.update(kw)

    monkeypatch.setattr("langchain_openai.ChatOpenAI", _FakeChat)
    monkeypatch.setattr("langchain.agents.create_agent", lambda **kw: kw)
    from langgraph_agent.graph import _build_real_graph

    _build_real_graph()
    assert captured["model"] == "gpt-4.1-mini"


def test_memory_disabled_by_default(monkeypatch):
    """No MEMORY_BACKEND -> no long-term memory (session-only, hermetic)."""
    monkeypatch.delenv("MEMORY_BACKEND", raising=False)
    from langgraph_agent.memory import get_memory

    assert get_memory() is None


def test_local_memory_recall_and_persist(monkeypatch, tmp_path):
    """The local backend persists a fact and recalls it by keyword overlap."""
    monkeypatch.setenv("MEMORY_BACKEND", "local")
    monkeypatch.setenv("MEMORY_DIR", str(tmp_path))
    monkeypatch.setenv("MEMORY_USER", "alice")
    from langgraph_agent.memory import get_memory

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
    from langgraph_agent.adapter import run_turn

    async for _ in run_turn("Remember my project is codenamed Falcon", "sess-a", fake=True):
        pass
    events = [ev async for ev in run_turn("what is my project codename?", "sess-b", fake=True)]
    assert any(ev.kind == "status" and "recalled" in ev.text for ev in events)
    assert any(ev.kind == "final" for ev in events)


# -- live token usage (per-call deltas) -------------------------------------


def test_usage_delta_parses_flat_message_metadata():
    """_usage_delta reads a single message's flat usage_metadata (one call),
    including cache-read details, and tolerates None."""
    from langgraph_agent.adapter import _usage_delta

    assert _usage_delta(None) == (0, 0, 0)
    assert _usage_delta({"input_tokens": 10, "output_tokens": 3}) == (10, 3, 0)
    assert _usage_delta(
        {"input_tokens": 10, "output_tokens": 3, "input_token_details": {"cache_read": 4}}
    ) == (10, 3, 4)


async def test_usage_deltas_accumulate_live_in_statusbar(monkeypatch, tmp_path):
    """Per-call usage deltas accumulate into the running in/out totals shown in
    the status bar (live), rather than the bar reflecting only the last delta."""
    monkeypatch.setenv("LANGGRAPH_AGENT_SESSIONS_DIR", str(tmp_path))

    async def streaming(*args, **kwargs):
        yield AgentEvent("usage", "", tokens_in=100, tokens_out=20)  # model call 1
        yield AgentEvent("token", "hi")
        yield AgentEvent("usage", "", tokens_in=150, tokens_out=35)  # model call 2
        yield AgentEvent("usage", "", tokens_in=0, tokens_out=0)     # reconciliation
        yield AgentEvent("final", "hi")

    monkeypatch.setattr("langgraph_agent.tui.run_turn", streaming)
    app = AgentApp(fake=True, session_id="usage-live")
    async with app.run_test() as pilot:
        app.query_one(CommandInput).value = "go"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert app._tok_in == 250   # 100 + 150 (+ 0)
        assert app._tok_out == 55   # 20 + 35
        assert "in 250 / out 55 tok" in _statusbar_text(app)


# -- think tool → reasoning routing -----------------------------------------


def _scripted_think_graph():
    """Model calls `think`, then `read_source`, then answers — to verify think
    calls surface as reasoning (no 🛠 panel) while real tools still pair up."""

    def model(state: MessagesState):
        msgs = state["messages"]
        did_read = any(isinstance(m, ToolMessage) and m.name == "read_source" for m in msgs)
        did_think = any(isinstance(m, ToolMessage) and m.name == "think" for m in msgs)
        if did_read:
            return {"messages": [AIMessage(content="review done")]}
        nxt = (
            {"name": "read_source", "args": {"path": "a.py"}, "id": "r1"}
            if did_think
            else {"name": "think", "args": {"thought": "read a.py first"}, "id": "t1"}
        )
        return {"messages": [AIMessage(content="", tool_calls=[nxt])]}

    def tools(state: MessagesState):
        last = cast(AIMessage, state["messages"][-1])
        return {
            "messages": [
                ToolMessage(content="ok", tool_call_id=tc["id"], name=tc["name"])
                for tc in last.tool_calls
            ]
        }

    g = StateGraph(MessagesState)
    g.add_node("model", model)
    g.add_node("tools", tools)
    g.add_edge(START, "model")
    g.add_conditional_edges(
        "model",
        lambda s: "tools" if cast(AIMessage, s["messages"][-1]).tool_calls else END,
    )
    g.add_edge("tools", "model")
    return g.compile()


async def test_think_tool_calls_surface_as_reasoning_not_tool_panels():
    from langgraph_agent.adapter import _stream_events

    graph = _scripted_think_graph()
    inputs = {"messages": [{"role": "user", "content": "review a.py"}]}
    events = [ev async for ev in _stream_events(graph, inputs, {})]

    reasoning = [ev for ev in events if ev.kind == "reasoning"]
    starts = [ev for ev in events if ev.kind == "tool_start"]
    ends = [ev for ev in events if ev.kind == "tool_end"]
    # the think call became a reasoning event carrying its thought text
    assert any("read a.py first" in ev.text for ev in reasoning)
    # and produced NO 🛠 panel: only the real read_source tool paired start/end
    assert [ev.tool for ev in starts] == ["read_source"]
    assert [ev.tool for ev in ends] == ["read_source"]
    assert all(ev.tool != "think" for ev in starts + ends)


def test_think_text_extracts_thought():
    from langgraph_agent.adapter import _think_text

    assert _think_text('{"thought": "plan the review"}') == "plan the review"
    assert _think_text("not json") == "not json"
    assert _think_text("") == "(thinking)"


async def test_pending_tool_panel_aborted_on_error(monkeypatch, tmp_path):
    """A turn that errors while a tool call is outstanding (no tool_end) must
    finalize the panel — stop its spinner — instead of ticking forever."""
    monkeypatch.setenv("LANGGRAPH_AGENT_SESSIONS_DIR", str(tmp_path))

    async def streaming(*args, **kwargs):
        yield AgentEvent("tool_start", "Agent · read_source", tool="read_source",
                         detail="{}", call_id="c1")
        yield AgentEvent("error", "boom")  # errors before the tool_end arrives

    monkeypatch.setattr("langgraph_agent.tui.run_turn", streaming)
    app = AgentApp(fake=True, session_id="err-tool")
    async with app.run_test() as pilot:
        app.query_one(CommandInput).value = "review"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        panels = list(app.query(ToolPanel))
        assert len(panels) == 1
        assert panels[0]._done is True           # spinner stopped, not orphaned
        assert "interrupted" in panels[0].title   # shows the aborted status
        assert app._pending == {}                 # cleared for the next turn
        assert app._exit_code == 1                # error propagated


def test_context_window_env_override(monkeypatch):
    """OPENAI_CONTEXT_WINDOW overrides the built-in per-model window; a bad or
    unset value falls back to the table / 128k default."""
    from langgraph_agent.pricing import context_cap, context_pct

    monkeypatch.delenv("OPENAI_CONTEXT_WINDOW", raising=False)
    assert context_cap("unknown-local-model") == 128_000  # default fallback

    monkeypatch.setenv("OPENAI_CONTEXT_WINDOW", "32768")
    assert context_cap("unknown-local-model") == 32_768   # override wins
    assert context_cap("gpt-4o") == 32_768                # even over the table
    assert context_pct("unknown-local-model", 16_384) == 50

    monkeypatch.setenv("OPENAI_CONTEXT_WINDOW", "not-a-number")
    assert context_cap("gpt-4o") == 128_000               # bad value ignored


async def test_thinking_panel_ordered_above_post_think_output(monkeypatch, tmp_path):
    """A thought that precedes output stays ABOVE it: text before a reasoning
    event is one bubble, the 💭 panel comes next, and text after starts a NEW
    bubble below — the thought never sinks under output it came before."""
    monkeypatch.setenv("LANGGRAPH_AGENT_SESSIONS_DIR", str(tmp_path))

    async def streaming(*args, **kwargs):
        yield AgentEvent("token", "let me look. ")
        yield AgentEvent("reasoning", "read a.py first", agent="Agent")
        yield AgentEvent("token", "the review")
        yield AgentEvent("final", "let me look. the review")

    monkeypatch.setattr("langgraph_agent.tui.run_turn", streaming)
    app = AgentApp(fake=True, session_id="think-order")
    async with app.run_test() as pilot:
        app.query_one(CommandInput).value = "review"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        log = app.query_one("#log", VerticalScroll)
        ordered = [w for w in log.children if isinstance(w, (AgentMessageWidget, ThinkingPanel))]
        assert [type(w).__name__ for w in ordered] == [
            "AgentMessageWidget", "ThinkingPanel", "AgentMessageWidget",
        ]
        assert ordered[0].text == "let me look. "  # pre-think bubble stays above
        assert ordered[2].text == "the review"      # post-think bubble below panel
        assert "✅" in ordered[1].title               # thinking marked done


async def test_think_reasoning_event_carries_duration():
    """The think tool's reasoning event is stamped with the step's duration
    (measured like a tool's), so the 💭 panel can show (Xs) like tool panels."""
    from langgraph_agent.adapter import _stream_events

    graph = _scripted_think_graph()
    inputs = {"messages": [{"role": "user", "content": "go"}]}
    events = [ev async for ev in _stream_events(graph, inputs, {})]
    reasoning = [ev for ev in events if ev.kind == "reasoning"]
    assert reasoning, "think call should surface a reasoning event"
    assert "read a.py first" in reasoning[0].text
    assert reasoning[0].duration >= 0.0  # a real, tracked duration


async def test_thinking_panel_shows_duration_only_when_tracked(monkeypatch, tmp_path):
    monkeypatch.setenv("LANGGRAPH_AGENT_SESSIONS_DIR", str(tmp_path))
    app = AgentApp(fake=True, session_id="t-dur")
    async with app.run_test() as pilot:
        log = app.query_one("#log", VerticalScroll)
        p = ThinkingPanel(AgentEvent("reasoning", "plan", agent="Agent", duration=0.7))
        await log.mount(p)
        await pilot.pause()
        assert "(0.7s)" in p.title and "✅" in p.title
        p2 = ThinkingPanel(AgentEvent("reasoning", "plan", agent="Agent"))  # no duration
        await log.mount(p2)
        await pilot.pause()
        assert "(0" not in p2.title and "✅" in p2.title  # no duration segment


def test_memory_dir_expanduser(monkeypatch, tmp_path):
    """A MEMORY_DIR with a leading ~ resolves under the home dir, not a literal
    './~' folder in the CWD (regression: expanduser was missing)."""
    from langgraph_agent.memory import get_memory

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
    from langgraph_agent.memory import get_memory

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
    from langgraph_agent.adapter import run_turn

    events = [ev async for ev in run_turn("hello", "sess-corrupt", fake=True)]
    assert any(ev.kind == "final" for ev in events)
    assert not any(ev.kind == "error" for ev in events)


def test_safe_id_blocks_traversal_and_caps_length(tmp_path, monkeypatch):
    """A session id becomes a filename, and it is user input.

    It must not escape the store dir, and it must not be long enough to raise
    OSError on write — that error would land after the model call was billed
    but before the answer was printed.
    """
    from langgraph_agent import sessions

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
    from langgraph_agent.adapter import reset_session, run_turn

    sid = "keeps-history"
    reset_session(sid)
    async for _ in run_turn("my name is Bob", sid, fake=True):
        pass
    async for _ in run_turn("recall it?", sid, fake=True, model="gpt-4o"):        # /model
        pass
    async for _ in run_turn("still?", sid, fake=True, model="gpt-4o", think=False):  # /thinking
        pass

    from langgraph_agent.adapter import _graph_for

    graph = _graph_for(sid, True, "gpt-4o", False)
    state = await graph.aget_state({"configurable": {"thread_id": sid}})
    assert len(state.values["messages"]) >= 6, "a settings switch dropped the history"

    reset_session(sid)
    graph = _graph_for(sid, True, None, True)
    state = await graph.aget_state({"configurable": {"thread_id": sid}})
    assert not state.values.get("messages"), "/new must still clear the conversation"


# --- interrupted tool calls ------------------------------------------------------


def _ai_with_calls(*ids):
    """An assistant message that asked for tools and is still waiting."""
    return AIMessage(
        content="working on it",
        tool_calls=[{"id": i, "name": f"tool_{n}", "args": {}} for n, i in enumerate(ids)],
    )


def test_an_unanswered_tool_call_gets_a_synthetic_result():
    """Providers reject a tool call with no result, so a turn killed between the
    model node and the tool node would brick the thread for good."""
    from langchain_core.messages import HumanMessage

    from langgraph_agent.adapter import repair_tool_call_pairs

    history = [HumanMessage(content="analyse this"), _ai_with_calls("a", "b", "c")]
    fixed, made, dropped = repair_tool_call_pairs(history)
    assert (made, dropped) == (3, 0)
    results = [m for m in fixed if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in results] == ["a", "b", "c"]
    assert all(m.status == "error" for m in results)
    # The tool may well have worked and only its result been lost, so the message
    # reports on the run and must not claim the tool itself failed.
    assert "no result was recorded" in results[0].content.lower()
    assert "tool failed" not in results[0].content.lower()


def test_results_that_did_arrive_are_left_alone():
    """A partially-answered batch keeps its real results and gains only the gaps."""
    from langgraph_agent.adapter import repair_tool_call_pairs

    history = [
        _ai_with_calls("a", "b", "c"),
        ToolMessage(content="real answer", tool_call_id="b", name="tool_1"),
    ]
    fixed, made, dropped = repair_tool_call_pairs(history)
    assert (made, dropped) == (2, 0)
    results = [m for m in fixed if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in results] == ["b", "a", "c"]
    assert results[0].content == "real answer"


def test_a_result_whose_call_is_gone_is_dropped():
    """The mirror-image break — a result with no call — which the API rejects
    just as hard."""
    from langchain_core.messages import HumanMessage

    from langgraph_agent.adapter import repair_tool_call_pairs

    history = [HumanMessage(content="hi"), ToolMessage(content="x", tool_call_id="ghost")]
    fixed, made, dropped = repair_tool_call_pairs(history)
    assert (made, dropped) == (0, 1)
    assert not [m for m in fixed if isinstance(m, ToolMessage)]


def test_a_healthy_history_is_returned_unchanged():
    from langchain_core.messages import HumanMessage

    from langgraph_agent.adapter import repair_tool_call_pairs

    history = [
        HumanMessage(content="hi"),
        _ai_with_calls("a"),
        ToolMessage(content="ok", tool_call_id="a", name="tool_0"),
        AIMessage(content="done"),
    ]
    fixed, made, dropped = repair_tool_call_pairs(history)
    assert (made, dropped) == (0, 0)
    assert fixed == history


async def test_a_broken_thread_heals_before_the_next_turn():
    """End to end: seed a thread with an interrupted tool call, then take a turn —
    it must answer rather than error, and say what it repaired."""
    from langgraph_agent.adapter import _graph_for, repair_tool_call_pairs

    sid = "heal-e2e"
    async for _ in run_turn("hi", sid, fake=True):
        pass
    graph = _graph_for(sid, True)
    cfg = {"configurable": {"thread_id": sid}}
    await graph.aupdate_state(cfg, {"messages": [_ai_with_calls("a", "b")]}, as_node="respond")

    events = [e async for e in run_turn("still there?", sid, fake=True)]
    assert not [e for e in events if e.kind == "error"]
    assert len([e for e in events if e.kind == "final"]) == 1
    assert any("unfinished tool call" in e.text for e in events if e.kind == "status")

    messages = (await graph.aget_state(cfg)).values["messages"]
    assert repair_tool_call_pairs(messages)[1:] == (0, 0), "thread must be left healthy"


async def test_a_healthy_thread_is_not_rewritten():
    """The repair runs every turn, so a clean thread must pay a read and nothing
    else — no status line, no checkpoint churn."""
    sid = "heal-noop"
    async for _ in run_turn("hi", sid, fake=True):
        pass
    events = [e async for e in run_turn("again", sid, fake=True)]
    assert not any("unfinished tool call" in e.text for e in events if e.kind == "status")
