# Interface Guide — TUI and Non-TUI Delivery

Every interface consumes the same **adapter contract**, so the interface layer is framework-independent. Implement the adapter for the chosen framework (§ Adapters), then wire it into the chosen interface (§ Textual, § Rich, § CLI, § API, § Library).

## Adapter contract

```python
# src/<pkg>/events.py
from dataclasses import dataclass
from typing import AsyncIterator

@dataclass
class AgentEvent:
    kind: str          # "token" | "reasoning" | "status" | "tool_start" | "tool_end" | "agent_start" | "agent_end" | "usage" | "final" | "error"
    text: str          # human-readable line; the minimal contract every interface can render
    agent: str = ""    # emitting agent's name/role ("" = app-level)
    tool: str = ""     # tool name (tool_* events)
    detail: str = ""   # args JSON (tool_start) / result snippet (tool_end)
    duration: float = 0.0
    ok: bool = True
    call_id: str = ""  # pairs tool_start with its tool_end
    depth: int = 0     # delegation depth; UIs indent by it (single agent: 0)
    tokens_in: int = 0   # usage events: prompt / completion / cache-read tokens
    tokens_out: int = 0
    tokens_cache: int = 0

# every framework adapter implements:
# async def run_turn(user_msg: str, session_id: str) -> AsyncIterator[AgentEvent]
```

Rules:
- `token` events carry streamed text deltas; `status` carries app-level progress lines; exactly one `final` (full answer) or `error` ends the stream.
- `tool_start`/`tool_end` (paired by `call_id`) power rich TUIs: collapsible per-call panels with args, result, duration, ✓/✗. Emit them wherever the framework exposes tool activity: LangGraph — streamed `AIMessage.tool_calls` + `ToolMessage`; Microsoft Agent Framework — streamed `function_call`/`function_result` Content deltas; CrewAI — `crewai_event_bus` `ToolUsageStartedEvent`/`ToolUsageFinishedEvent`.
- `agent_start`/`agent_end` mark sub-agent dispatch/return in multi-agent systems.
- `reasoning` carries the model's thinking (reasoning-model `reasoning_content`, or a `think_tool`'s thought in a multi-agent build); the TUI renders it in a collapsible 💭 panel, toggled by `/toggle_thinking`. Optional — emit it only where the framework surfaces reasoning. Accept an optional `think: bool = True` on `run_turn` that suppresses these events (and any fake canned thought) when off, so the toggle works end-to-end and headless (`--no-thinking`).
- `usage` carries per-turn token counts (`tokens_in`/`tokens_out`/`tokens_cache`) from the framework's usage metadata; the status bar accumulates them. Emit exactly one per turn (all-zero in fake mode).
- A plain interface may render only `kind`/`text`; the structured fields are additive — never make them load-bearing for correctness.
- The adapter owns session state (thread ids / agent instances), keyed by `session_id`.

## Adapters

### LangGraph adapter (async-native)

```python
# src/<pkg>/adapter.py
from .events import AgentEvent
from .graph import build_graph

_graph = build_graph()

async def run_turn(user_msg: str, session_id: str):
    config = {"configurable": {"thread_id": session_id}}
    parts: list[str] = []
    try:
        async for chunk, _meta in _graph.astream(
            {"messages": [{"role": "user", "content": user_msg}]},
            config, stream_mode="messages",
        ):
            if getattr(chunk, "content", None):
                parts.append(chunk.content)
                yield AgentEvent("token", chunk.content)
        yield AgentEvent("final", "".join(parts))
    except Exception as e:
        yield AgentEvent("error", str(e))
```

> **Multi-agent variant:** `examples/langgraph-supervisor-agent/src/langgraph_supervisor_agent/adapter.py` maps a supervisor team by streaming `astream(stream_mode="updates")` (one payload per node) and tagging each event with its `agent` and a `depth` (supervisor 0, specialists 1) the TUI indents. The final answer is the *writer's* message, not the last one (which is the supervisor routing to "done").

### Microsoft Agent Framework adapter (async-native)

`Agent` is stateless — conversation memory lives in a per-session `AgentSession`. Iterate `agent.run(msg, stream=True, session=...)` and switch on each streamed `Content`'s `.type`:

```python
from .agents import build_agent
from .events import AgentEvent

_sessions: dict[str, tuple] = {}    # session_id -> (agent, AgentSession)

async def run_turn(user_msg: str, session_id: str):
    entry = _sessions.get(session_id)
    if entry is None:
        agent = build_agent()
        entry = _sessions[session_id] = (agent, agent.create_session(session_id=session_id))
    agent, session = entry
    parts: list[str] = []
    try:
        async for update in agent.run(user_msg, stream=True, session=session):
            for content in update.contents or []:
                if content.type == "text" and content.text:
                    parts.append(content.text)
                    yield AgentEvent("token", content.text)
                elif content.type == "text_reasoning" and content.text:
                    yield AgentEvent("reasoning", content.text)
                # content.type "function_call"/"function_result" -> tool_start/tool_end
                # (pair on content.call_id); "usage" -> content.usage_details
        yield AgentEvent("final", "".join(parts))
    except Exception as e:
        yield AgentEvent("error", str(e))
```

### Pydantic AI adapter (async-native)

`Agent` is stateless — pass the previous run's `all_messages()` back as `message_history`. `run_stream_events` yields one flat, typed event stream; dispatch with `isinstance` so the type checker narrows:

```python
from pydantic_ai import (
    PartDeltaEvent, TextPartDelta, ThinkingPartDelta,
    FunctionToolCallEvent, FunctionToolResultEvent, RetryPromptPart, AgentRunResultEvent,
)
from .agents import build_agent
from .events import AgentEvent

_sessions: dict[str, object] = {}          # session_id -> Agent
_history: dict[str, list] = {}

async def run_turn(user_msg: str, session_id: str):
    agent = _sessions.setdefault(session_id, build_agent())
    parts: list[str] = []
    try:
        async with agent.run_stream_events(
            user_msg, message_history=_history.get(session_id) or None
        ) as stream:
            async for ev in stream:
                if isinstance(ev, PartDeltaEvent) and isinstance(ev.delta, TextPartDelta):
                    parts.append(ev.delta.content_delta or "")
                    yield AgentEvent("token", ev.delta.content_delta or "")
                # PartDeltaEvent/ThinkingPartDelta -> reasoning; FunctionToolCall/ResultEvent
                # -> tool_start/tool_end (pair on .tool_call_id; RetryPromptPart = not ok)
                elif isinstance(ev, AgentRunResultEvent):
                    _history[session_id] = ev.result.all_messages()   # persist for next turn
                    # ev.result.usage -> .input_tokens/.output_tokens/.cache_read_tokens
        yield AgentEvent("final", "".join(parts))
    except Exception as e:
        yield AgentEvent("error", str(e))
```

### OpenAI Agents SDK adapter (async-native)

`Agent` is stateless — keep the running input list per session (`result.to_input_list()`). `Runner.run_streamed(...).stream_events()` yields typed events; dispatch with `isinstance` + the `RunItemStreamEvent.name`:

```python
from agents import RawResponsesStreamEvent, Runner, RunItemStreamEvent
from openai.types.responses import ResponseTextDeltaEvent
from .agents import build_agent
from .events import AgentEvent

_sessions: dict[str, object] = {}          # session_id -> Agent
_history: dict[str, list] = {}

async def run_turn(user_msg: str, session_id: str):
    agent = _sessions.setdefault(session_id, build_agent())
    input_items = _history.get(session_id, []) + [{"role": "user", "content": user_msg}]
    parts: list[str] = []
    try:
        result = Runner.run_streamed(agent, input_items)
        async for ev in result.stream_events():
            if isinstance(ev, RawResponsesStreamEvent) and isinstance(ev.data, ResponseTextDeltaEvent):
                parts.append(ev.data.delta or "")
                yield AgentEvent("token", ev.data.delta or "")
            elif isinstance(ev, RunItemStreamEvent) and ev.name == "tool_called":
                raw = ev.item.raw_item              # ResponseFunctionToolCall: .name/.arguments/.call_id
                yield AgentEvent("tool_start", "", tool=raw.name, call_id=raw.call_id)
            # ev.name == "tool_output" -> tool_end (ev.item.output; call_id in raw_item dict)
        _history[session_id] = result.to_input_list()          # persist for next turn
        # result.final_output; result.context_wrapper.usage -> .input_tokens/.output_tokens
        yield AgentEvent("final", "".join(parts) or str(result.final_output or ""))
    except Exception as e:
        yield AgentEvent("error", str(e))
```

Disable the SDK's built-in tracing (`set_tracing_disabled(True)`) — it uploads to OpenAI and needs a key — and use the shipped OTel `tracing.py` instead.

### CrewAI adapter (sync framework → thread + queue bridge)

`kickoff()` is synchronous — NEVER call it on the UI event loop. Bridge callbacks through an `asyncio.Queue`:

```python
import asyncio
from .crew import build_crew
from .events import AgentEvent

async def run_turn(user_msg: str, session_id: str):
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[AgentEvent | None] = asyncio.Queue()

    def emit(ev: AgentEvent):
        loop.call_soon_threadsafe(queue.put_nowait, ev)

    def kickoff():
        try:
            crew = build_crew()
            crew.step_callback = lambda step: emit(AgentEvent("status", f"step: {type(step).__name__}"))
            crew.task_callback = lambda out: emit(AgentEvent("status", f"task done: {out.description[:60]}"))
            result = crew.kickoff(inputs={"topic": user_msg})
            emit(AgentEvent("final", result.raw))
        except Exception as e:
            emit(AgentEvent("error", str(e)))
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)     # sentinel

    task = asyncio.create_task(asyncio.to_thread(kickoff))
    while (ev := await queue.get()) is not None:
        yield ev
    await task
```

CrewAI emits no token deltas by default — surface `status` progress + one `final`. For finer progress, subscribe to `crewai_event_bus` (see crewai-guide.md) and `emit()` from the handlers.

### Vercel AI SDK adapter (TypeScript — REPL, not Textual)

The TypeScript track (`examples/vercel-ai-agent/`) ships a streaming **REPL** + headless CLI rather than a Textual TUI. The adapter contract is the same shape, but `AgentEvent` fields are **camelCase** (`tokensIn`, `callId`, `durationMs`) and `runTurn` is an async generator. Map `streamText(...).fullStream` parts:

```ts
// src/adapter.ts
import { streamText, stepCountIs } from "ai";
const result = streamText({ model, system: INSTRUCTIONS, messages, tools, stopWhen: stepCountIs(6) });
for await (const part of result.fullStream) {
  if (part.type === "text-delta") yield ev("token", part.text);
  else if (part.type === "tool-call") yield ev("tool_start", "", { tool: part.toolName, callId: part.toolCallId });
  else if (part.type === "tool-result") yield ev("tool_end", "", { callId: part.toolCallId, detail: String(part.output) });
}
const usage = await result.usage;    // .inputTokens / .outputTokens
```

Full details in `references/vercel-ai-guide.md`.

## Headless mode (REQUIRED in every delivered agent)

Regardless of the chosen interface, `main.py` MUST support a headless entry — it is what makes smoke tests, CI, and the eval harness (evaluation-guide.md) possible:

```bash
python -m <pkg>.main --prompt "query"          # one turn: status → stderr, final answer → stdout, exit 0
python -m <pkg>.main --prompt "query" --fake   # deterministic offline fake model (answers contain "FAKE-OK")
```

`--fake` swaps in an in-process deterministic model but MUST still exercise the real framework execution path (compiled graph / crew loop / agent loop). Without `--fake`, model selection comes from the OpenAI-compatible env contract: `OPENAI_MODEL`, `OPENAI_API_KEY`, optional `OPENAI_API_BASE` for any OpenAI-compatible server (key defaults to `"dummy"` when a base URL is set). The scaffolds under `examples/` implement both — copy, don't reinvent.

---

## § Textual — full TUI (default for interactive/conversational agents)

Add `textual>=1.0` to dependencies.

```python
# src/<pkg>/main.py
"""Chat TUI. Run: python -m <pkg>.main   Headless smoke: python -m <pkg>.main --once "hi" """
import sys

from textual import work
from textual.app import App, ComposeResult
from textual.containers import Vertical
from textual.widgets import Footer, Header, Input, RichLog

from .adapter import run_turn
from .events import AgentEvent


class AgentApp(App):
    TITLE = "Agent"
    BINDINGS = [("ctrl+q", "quit", "Quit")]  # never bind ctrl+c to quit — see Console refinements
    CSS = """
    RichLog { border: round $accent; padding: 0 1; }
    Input { dock: bottom; }
    """

    def __init__(self, once: str | None = None):
        super().__init__()
        self._once = once

    def compose(self) -> ComposeResult:
        yield Header()
        with Vertical():
            yield RichLog(wrap=True, markup=True, id="log")
        yield Input(placeholder="Ask the agent…")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one(Input).focus()
        if self._once:
            self.stream_response(self._once)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        msg = event.value.strip()
        if not msg:
            return
        event.input.clear()
        self.query_one("#log", RichLog).write(f"[bold cyan]you[/] {msg}")
        self.stream_response(msg)

    @work(exclusive=True)
    async def stream_response(self, msg: str) -> None:
        log = self.query_one("#log", RichLog)
        buf = ""
        async for ev in run_turn(msg, session_id="tui"):
            if ev.kind == "token":
                buf += ev.text                      # accumulate; write once on final
            elif ev.kind == "status":
                log.write(f"[dim]• {ev.text}[/]")
            elif ev.kind == "final":
                log.write(f"[bold green]agent[/] {ev.text or buf}")
            elif ev.kind == "error":
                log.write(f"[bold red]error[/] {ev.text}")
        if self._once:
            self.exit()


if __name__ == "__main__":
    once = sys.argv[2] if len(sys.argv) > 2 and sys.argv[1] == "--once" else None
    AgentApp(once=once).run()
```

Notes:
- `@work` keeps the event loop responsive — REQUIRED; a bare `await` over a long agent call inside a handler is acceptable only because handlers are async, but a worker also gives cancellation (`exclusive=True` cancels the previous turn).
- **Markup safety (verified crash class):** agent/tool output routinely contains literal brackets (`[Searcher]`, `[/path]`) that a `markup=True` RichLog interprets or swallows as tags. Either `rich.markup.escape()` every event text, or — better — build lines from `rich.text.Text` and never enable markup.
- For live token rendering replace the accumulate-then-write with a `Markdown` widget updated per token (`await md.update(buf)`); RichLog is append-only.
- The `--once` flag gives the TUI itself a headless round-trip; the scaffolds additionally expose the `--prompt`/`--fake` headless contract from § Headless mode — deliver both.

### Upgrade: rich agent console (default for tool-using and multi-agent agents)

The RichLog chat above is the floor. Agents whose value is *doing things* (tools, sub-agents) should ship the console pattern implemented by the scaffolds' `tui.py` (canonical reference: the scaffold TUIs; full multi-agent instance: a delegation-chain build like deep-research):

- **Config bar** — a docked `Static` showing endpoint (`OPENAI_API_BASE` or the cloud default), model, and FAKE/live mode. Users must see at a glance what the agent is talking to.
- **Message bubbles + input marker** — render the user's turn as a right-aligned rounded bubble and each agent reply as a left bubble, so the conversation reads like a modern chat client. `UserMessageWidget(Horizontal, classes="user-row")` composes an inner `Static(Text(query), classes="user-bubble")` — wrap the query in `rich.text.Text`, never a raw string — with a `"Click to copy"` tooltip and an `on_click` → `self.app.copy_to_clipboard(self._query)`; store the prompt as `self._query`, NOT `self.query`, which shadows `Widget.query()` (the DOM query method) on the instance; CSS `.user-row { align-horizontal: right }` + `.user-bubble { border: round $primary; background: $primary 20%; max-width: 80% }`. `AgentMessageWidget(Static, classes="agent-msg")` renders a green `● Agent` header (`rich.text.Text`) above a `rich.markdown.Markdown` body via `rich.console.Group`; CSS `.agent-msg { border-left: thick $success; background: $boost }`. **Stream the reply live:** on the first `token` event mount ONE empty `AgentMessageWidget` and grow it with `append_text` per token (re-rendering the Markdown), rather than buffering and mounting only at `final`; give it an `append_text` and a `set_duration(seconds)` that adds a dim `(Xs)` run time to the header, stamped from a `time.monotonic()` captured at turn start when `final` arrives (`final` also reconciles the text if the adapter sends a canonical answer). Mount the user bubble at `_start_turn`, the agent bubble on the first token (or at `final` if a turn streamed nothing), and both in `_replay_transcript`. Wrap the `CommandInput` in a docked `Horizontal(id="prompt-row")` (`border: round $accent`) led by a `Static("❯", id="prompt-marker")`; set `#prompt { border: none; background: transparent }`. **Three Textual traps:** (1) name the agent widget's re-render method `_update_content`, NEVER `_render` — `_render` shadows Textual's internal `Widget._render()` (the layout-visual hook) and crashes reflow with `'NoneType' object has no attribute 'get_height'`; (2) a `Group`-backed `Static` has no `.render().plain`/`.visual.plain`, so assert an agent bubble via its `.text` attribute, not the log's plain-text scrape; (3) `Static` defaults to `markup=True`, so pass the user's query as `Text(query)` (never `Static(raw_str)`) or bracketed input like `[/path]` raises `MarkupError`.
- **Tool-call panels** — replace `RichLog`-as-transcript with a `VerticalScroll` of mounted `Collapsible`s. Each `tool_start` mounts a collapsed panel whose title reads `` `🛠 \[<agent>] <tool> <braille-spinner> (Xs)` `` — a `set_interval(0.1, …)` ticks a live braille spinner + elapsed seconds while the call runs — and whose body holds two `RichLog`s (`Arguments`, `Result`). Its paired `tool_end` (matched by `call_id`) stops the spinner, rewrites the title to `` `🛠 \[<agent>] <tool> ✅ (1.2s)` `` (`❌` when `not ev.ok`), and writes the result. Escape the bracket as `\[` so the title's markup renders `[agent]`, not a tag. Depth rails: `.orchestrator-tool { border-left: vkey blue }` / `.subagent-tool { border-left: vkey purple }` + `styles.margin = (0, 2, 1, 2 + depth * 4)` so nested sub-agent tools indent under their parent. (Textual trap: tool args/results carry literal brackets — build the `RichLog`s with `markup=False` so they can never raise `MarkupError`.)
- **Sub-agent visibility (multi-agent)** — sub-agents invoked *inside* a delegation tool are invisible to framework streaming. Wrap every agent's tools at build time with a tracer that pushes `tool_start`/`tool_end` (+ `agent_start`/`agent_end` from the delegate tool) onto an `asyncio.Queue`; the adapter runs the graph with `ainvoke` and drains the queue concurrently. Render `agent_start` as a `▶ <who> executing…` line (bold blue) and `agent_end` as `✅ <who> done (Xs)` (green; `❌` bold-red on failure), each a mounted `Static(Text(...))` given the same depth rail + `margin = (0, 2, 0, 2 + depth * 4)` so the sub-agent's work visibly nests. Framework-independent, works identically under fake mode.
- **Reasoning panel** — render `reasoning` events as a collapsed `Collapsible` titled `` `💭 <agent> · thinking` `` holding the thought (indent by `depth * 4`); give it an `on_click` that expands it when collapsed so the whole row is a hit target. Reasoning-model streams set it from `reasoning_content`; a multi-agent build maps its `think_tool` thought to a `reasoning` event. **Make `/toggle_thinking` a real end-to-end toggle, not just a display gate:** thread a `think: bool` from the app (`show_thinking`) through `run_turn(…, think=…)` into the adapter, which drops `reasoning` events (and the fake path's canned thought) when off — and, where the framework can withhold the reasoning itself (a multi-agent `think_tool` omitted from the toolset; a CrewAI `reasoning=` flag), disable generation at the source. Expose the same as a `--no-thinking` headless flag. The toggle takes effect on the next turn (the per-turn graph is already built); reflect the current state live in the status bar (below). Note the model-level nuance: for a true reasoning model the chain-of-thought is a model-config concern (`reasoning_effort`) — the toggle governs the trace the console requests/shows.
- **Processing indicator** — the moment a turn starts (right after mounting the user bubble) mount an inline `ProcessingWidget(Static, classes="agent-msg")` that renders `● <agent> <braille-spinner> (Xs)` via a `set_interval(0.1, …)` tick; `stop()` (remove) it the instant the first visible event arrives (reasoning / tool_start / agent_start / final), and swap it to `● <agent> ✖ <error>` on a fatal error. Immediate feedback while the model is still thinking before any output.
- **Command palette + history** — a docked `OptionList` above the input renders each matching command as `` `/cmd — description` ``; ↑/↓ select, Tab/→ fill, Enter runs. ↑/↓ with the palette closed walk prompt history. Core Textual, no extra dependency. `_COMMANDS` is the single source for the palette, `/help`, and dispatch:
  ```python
  from textual.widgets import Input, OptionList
  from textual.widgets.option_list import Option

  _COMMANDS = [("/clear", "clear the transcript view"), ("/quit", "exit")]  # + app-specific

  class CommandInput(Input):
      """Palette nav + prompt history. Uses event.stop() so Tab does not move
      focus and Enter is never double-handled (it submits via Input's binding;
      the app expands the highlighted command in on_input_submitted)."""
      def __init__(self, *a, **k):
          super().__init__(*a, **k)
          self._history, self._history_index = [], -1
      def on_key(self, event):
          ol = self.app.query_one("#command-list", OptionList)
          if ol.display and ol.option_count:
              if event.key == "up":
                  ol.highlighted = max(0, (ol.highlighted or 0) - 1); event.stop(); event.prevent_default()
              elif event.key == "down":
                  ol.highlighted = min(ol.option_count - 1, (ol.highlighted or 0) + 1); event.stop(); event.prevent_default()
              elif event.key in ("tab", "right"):
                  self.value = ol.get_option_at_index(ol.highlighted).id; self.cursor_position = len(self.value); event.stop(); event.prevent_default()
              return  # enter falls through to Input's submit binding
          # palette closed: ↑/↓ recall history (omitted for brevity)
      def record_history(self, v):
          if v and (not self._history or self._history[-1] != v): self._history.append(v)
          self._history_index = -1
  ```
  In `compose`, yield an `OptionList(id="command-list")` (`display=False`, `can_focus=False`) above the `CommandInput`. `on_input_changed`: if the value starts with `/` and has no space, filter `_COMMANDS`, `add_option(Option(Text(f"{c}   {d}"), id=c))`, `highlighted = 0`, show; else hide. `on_input_submitted`: if the palette is open, expand a `/prefix` to the highlighted `id` before dispatch, then `record_history` and hide. (Textual traps: Tab moves focus and `prevent_default()` alone does **not** suppress it — use `event.stop()`; and never manually re-post `Input.Submitted` on Enter or it double-fires alongside the binding.)
- **Built-in commands** — beyond `/clear` + `/quit`: `/help` (list `_COMMANDS`), `/config` (endpoint · model · mode, plus quotas for a multi-agent build), `/compact` (summarize older turns to shrink the running context — see the refinement below). Multi-agent/workspace builds add `/new`, `/files [NAME]` (list/view workspace files), `/sessions`, `/resume NAME`.
- **Session persistence** — persist a transcript (`{query, answer}` per turn) so `/sessions` lists past sessions and `/resume NAME` replays one; expose the same via `--list-sessions` / `--resume NAME`. A workspace build writes `transcript.jsonl` beside its files; a plain conversational agent uses a home-dir store (`~/.<agent>/sessions/`). Replaying restores the *visible* conversation, not in-process model memory — say so.
- **Headless parity** — the CLI renders the same events as indented bullets (`{"  " * depth}• [agent] tool ✓ (1.2s)` to stderr), so `--prompt` runs show the same activity trace.
- **Status bar** — a second docked `Static` above the input: `` `<model> · <provider> · ctx N% of CAP · in/out tok · $cost · thinking on/off` `` (+ `cache N` when the endpoint reports `input_token_details.cache_read`). A `set_interval(0.1, …)` tick appends a spinner + `working Ns` elapsed while a turn runs, and a `⏳ N queued` count. Totals come from the `usage` event the adapter emits from framework usage metadata (LangChain `get_usage_metadata_callback`; Microsoft Agent Framework `usage` Content `usage_details`; CrewAI `crew.usage_metrics`); context % is last-turn input tokens over a small model→context-window map (fallback 128k), and `CAP` shows that window's absolute size via a `_fmt_tokens` helper (`128000 → 128k`, `1047576 → 1M`) so the percentage is legible without knowing each model's ceiling. The `$cost` segment prices in/out tokens off a small model→rate table (override via `OPENAI_INPUT_COST_PER_1M`/`OPENAI_OUTPUT_COST_PER_1M`; omit the segment entirely for an unknown model rather than show a wrong number). The `thinking on/off` segment mirrors `show_thinking` (green/red) — re-render the bar inside `/toggle_thinking` so it flips immediately. Prefer a single live status bar over a static banner field for any state the user can toggle mid-session, so it never goes stale.
- **Cancel + message queue** — Esc cancels the running turn (cancel the `@work` worker; the adapter's `finally` cancels the framework run, and the stream loop's `finally` resets `_busy` + drains the queue). Enter while a turn runs enqueues the message, delivered after it finishes (queued follow-up, **not** mid-turn injection — the per-turn graph can't be steered live; say so); Alt+↑ restores the last queued message. Gate submission on a `_busy` flag so `exclusive=True` never cancels an in-flight turn.
- **Collapse toggles + click-to-expand** — `Ctrl+O` collapses/expands all tool panels, `Ctrl+T` all thinking panels (iterate `self.query(ToolPanel)` / `query(ThinkingPanel)`, set `.collapsed`). Distinct from `/toggle_thinking`, which stops new reasoning from being generated/shown. Also give each panel an `on_click` that expands it when collapsed (whole-row hit target); set `App.ALLOW_SELECT = False` so a click always toggles instead of starting a text selection, and add `CollapsibleTitle:focus { background: transparent; text-style: none }` to kill the default blue focus box on the title.
- **Scrolling** — reserve `↑/↓` for prompt history, so scroll the `#log` `VerticalScroll` on `PgUp`/`PgDn`, `Shift+↑/↓`, `Ctrl+Home`/`Ctrl+End` (App `BINDINGS` → `action_scroll_log_*` calling `self._logview().scroll_page_up()` etc. — name this helper `_logview`, NOT `_log`, which shadows Textual's `App._log` logging backend) and the mouse wheel (`on_mouse_scroll_up`/`on_mouse_scroll_down` → `scroll_up`/`scroll_down`, then `event.stop()`). Set `App.ENABLE_COMMAND_PALETTE = False` so Textual's own Ctrl+P palette never swallows your command keys.
- **Modal pickers** — `/resume` and `/model` with no arg open a `ModalScreen`: a `SelectScreen` (OptionList; Enter selects, Esc cancels, `dismiss(id|None)`) for sessions, a one-field `ModelScreen` for the model. `/resume NAME`/`/model NAME` still work inline. `/model` sets a session override threaded into `run_turn(…, model=…)` → the builder's model factory.
- **More commands** — `/copy` (last answer → `App.copy_to_clipboard`), `/export NAME.html|NAME.jsonl` (write the transcript; HTML-escape all content), `/hotkeys` (list keys), `/theme` (toggle `self.theme` dark↔light, fall back to `self.dark`).
- **@file references** — when the trailing input token starts with `@`, the palette lists this session's workspace files; accepting replaces only that token so a query can cite `@file.md`. (Workspace builds only.)
- Textual traps: read `Static` text via `.render().plain` (no `.renderable`); wrap `query_one("#command-list")` in try/except (absent on modal screens and during teardown); handle Alt+↑ in `CommandInput.on_key` (App bindings don't fire while the Input holds focus).

### Console refinements (apply these — they ship in the scaffolds' `tui.py`)

The refinements below supersede a few specifics above; the `langgraph-agent` scaffold is the reference implementation. Keep them when copying a scaffold and apply them to any TUI you hand-build.

- **Flat transcript layout (not chat pills).** Render the user's turn as a **full-width flat bar** — `UserMessageWidget(Static, classes="user-bubble")` holding `Text.assemble(("User (Click to Copy): ", "bold"), query)` — not a right-aligned rounded bubble; CSS `.user-bubble { width: 1fr; padding: 1 2; background: #303030 }`. Give the block-level turn widgets (`.user-bubble`, `.agent-msg`) vertical margin on **both** sides (`margin: 1 0 1 0`), not just top — a plain status line (the `_line` Static, e.g. `• recalled N memory item(s)`) has no margin of its own, so a top-only margin lets it butt flush against the bubble above it. Bottom margin on the blocks (rather than a margin on every `_line`) keeps multi-line list output like `/help` tight while guaranteeing a gap between distinct blocks. The agent reply is a plain **`Agent: (Xs)`** entry — one `Markdown` block `f"**{author}:**{dur}\n{text}"` (a single `\n` is a soft break, so the reply starts on the header line) — not a green `● Agent` header with a `$success` border; CSS `.agent-msg { padding: 0 1 }` (no border/tint). `ProcessingWidget` matches: `f"{agent}: {spinner} (Xs)"`, not `● Agent`.
- **Chronological ordering (critical).** The reply is one *persistent* bubble (`self._answer`) created on the first `token`. On **`tool_start` AND `reasoning`, set `self._answer = None`** so any text streamed *after* a tool call / thought starts a NEW bubble *below* that panel — otherwise post-tool text appends to the bubble above the panel and the answer floats over tools/thoughts that finished first. At `final`, only `set_duration()` on the current bubble — do **not** overwrite its text with the full answer (the streamed bubbles already hold it; overwriting duplicates the pre-tool segment). Mirror this in `_replay_transcript`.
- **Persistent working indicator.** Re-mount the `ProcessingWidget` (`_show_processing()`) after every `tool_end` and `reasoning` (not just at turn start) so the `● Agent ⠋` spinner is visible in the gaps between a finished tool and the next output; the next streamed event's `_stop_processing()` removes it before mounting, so it never lingers or breaks order.
- **Finalize orphaned panels on error/cancel.** Give `ToolPanel` an `abort(note="interrupted")` that stops its self-timer and titles it `🛠 [agent] tool ⚠ interrupted (Xs)`. In `stream_response`'s `finally`, abort every panel still in `self._pending` and clear it — otherwise a turn that errors or is cancelled leaves tool panels spinning forever.
- **`think` tool = visible reasoning on any model.** Standard chat models (e.g. `gpt-4.1-mini`) emit no `reasoning_content`, so "thinking on" shows nothing. Ship a no-op `think(thought)` scratchpad tool, gated by the `think` flag: `build_graph(think=True)` adds it to the toolset **and** appends a prompt line ("call `think` before acting"); `think=False` omits both (no thinking cost). The adapter routes a `think` tool call to a **`reasoning`** event (its `thought` arg is the text) instead of a 🛠 panel, and **stamps the step's duration** (measured like a tool's: registration → result) so the panel can show `(Xs)`. Alias the import (`from .tools import think as think_tool`) — the `think` bool param shadows the function otherwise.
- **Thinking panel = a tool panel, color-coded.** `ThinkingPanel` gets the same treatment as `ToolPanel` — accent bar, `margin (1,2,1,…)`, padded title, same title weight — with only a **grey** bar (`border-left: vkey #6b6b6b`) to tell reasoning apart. Title: `💭 [agent] thinking ✅{ (Xs) when duration>0 }` (the ✅ marks the thought done vs. the live processing spinner). Same `[agent]` bracket format as tools.
- **Emoji width.** Use the plain 🛠 (U+1F6E0) in titles — do **not** add the VS16 selector (`️`): Rich measures it as 2 cells but many terminals paint 1, leaving a stray black cell at the line end. Same rule for any emoji whose `rich.cells.cell_len` disagrees with the terminal.
- **Live per-call token usage.** Emit `usage` as **per-call deltas** as each model call completes (the final chunk's `usage_metadata`), and a final reconciliation event carrying `total − already-emitted` (so providers that don't stream per-call usage still get the right total; fake mode → one all-zero event). Every consumer **accumulates** (`+=`): the status bar (derive `ctx%` from the cumulative input, not one delta), the headless usage line, and the tracing span. Counts then climb during the turn instead of jumping at the end.
- **Layout sizing & scrollbars.** Do **not** `dock: bottom` the status bar — it collides with the `Footer` on the same row and hides the model/token counts; let it flow below the log (`height: 3; content-align: left middle`). Give tool-result `RichLog`s `overflow-y: auto` (RichLog defaults to `scroll`, whose always-on thumb reads as a black square on short content) and `overflow-x: hidden`. Pad the `Footer` (`padding: 0 2`) and tool/thinking titles (`padding: 1 1`); a taller input (`#prompt { height: 3; padding: 1 0 }` + matching `#prompt-marker`) is easier to type in.
- **Explicit thinking command.** Alongside `/toggle_thinking`, add `/thinking on|off` (bare toggles) via a shared `_set_thinking(on)` helper that flips `show_thinking`, re-renders the status bar, and reports the new state. It threads through `run_turn(think=…)` to gate the `think` tool on the next turn.
- **Context window override.** `context_cap()` reads `OPENAI_CONTEXT_WINDOW` first (positive int wins over the built-in table, then 128k fallback), so `ctx%` is right for a custom gateway or an unrecognized local model; document it in `.env.example`.
- **Durations roll to minutes past 60s.** Add one helper in `events.py` — `format_duration(seconds, *, precise=True)`: under 60s it stays in seconds (`"45.2s"`, or `"3s"` when `precise=False` for the live "working" ticker), at ≥60s it switches to `"1m 05s"` / `"2m 34s"`. Route **every** user-facing duration through it: the adapter's `tool_end` text, and in `tui.py` the tool-panel spinner/`✅`/`⚠ interrupted` titles, the `💭 thinking` duration, the agent-reply header `(Xs)`, the `ProcessingWidget` spinner, and the status-bar `working …` timer (this last one only, with `precise=False`). Long IBKR/auth/tool calls then read `1m 35s`, not `95.0s`.
- **Selection & copy = the terminal's, not the app's.** Don't build in-app selection (`ALLOW_SELECT` stays `False`). The mouse is captured by default so **scroll-wheel and clicks work**, and native text selection uses the terminal's **modifier drag** (⌥ on macOS, Shift on many Linux terminals), copied with the terminal's own Ctrl/Cmd+C. This is a genuine either/or: with the mouse captured you get scroll but selection needs the modifier; release the mouse and plain-drag selects but scroll stops. So offer an **`F2` toggle** — `action_toggle_mouse` flips `self._mouse_released`, calling the driver's `_disable_mouse_support()` / `_enable_mouse_support()` (guarded — degrade gracefully if absent) so a user can drop into modifier-free plain-drag selection and back. Document both in `_HOTKEYS`. (Do **not** add click-to-copy on the reply — a stray click must not grab the whole answer.)
- **Prompt always focused.** Clicking a collapsible panel focuses its title and steals focus from the input. Add `on_descendant_blur` → `call_after_refresh(self._refocus_prompt)`, where `_refocus_prompt` re-focuses the `CommandInput` **unless a modal is active** (`isinstance(self.screen, (ModelScreen, SelectScreen))` → return, so pickers keep their own focus). Typing then always lands in the prompt, even after a click or a text selection.
- **Theme the scrollbars.** An unstyled scroll container (`#log`, tool `RichLog`s, `#command-list`) renders Textual's default scrollbar — a stark black track with a blue thumb — which reads as an ugly black gutter next to the `round $accent` border. Style them to blend: `scrollbar-size-vertical: 1; scrollbar-background: $surface; scrollbar-color: $accent 40%` (+ `-hover`/`-active` at higher opacity). Thin, dark track, accent-colored grip.
- **Ctrl+C must not quit; quit on Ctrl+Q.** Do **not** bind `("ctrl+c", "quit")` — users reflexively hit Ctrl+C to copy/interrupt, and killing the agent by accident is maddening. Bind quit to **`("ctrl+q", "quit", "Quit")`** and leave Ctrl+C alone: Textual's built-in `ctrl+c → help_quit` (system binding) then stays active and shows a "Press Ctrl+Q to quit the app" notice instead of exiting. (This is Textual's own default — overriding `ctrl+c` is what breaks it.)
- **`/compact` — shrink the running context.** A long conversation grows the input token count every turn (each turn resends the whole history); `/compact` summarizes the older turns and rewrites the session so the model carries a compact recap instead. Add **`adapter.compact_session(session_id, fake, model, think) → {"removed","kept","summary"}`**: read the session's stored history, keep the last `keep_last` (≈4) messages **verbatim**, summarize the rest into one seed message, and rewrite the store as `[summary_seed, *tail]`. Two invariants make it robust: (1) advance the cut **forward to a user-message boundary** so the kept tail never starts on a bare tool/assistant result (which providers reject without its originating call); (2) in **fake mode stub the summary** (`f"[compacted {n} earlier message(s)]"`) with no model call, so it runs offline in tests. Where the history lives — and thus what you rewrite — is per-framework: **LangGraph** rewrites the checkpointer thread via `aget_state` + `aupdate_state(config, {"messages":[RemoveMessage(id=REMOVE_ALL_MESSAGES), seed, *tail]}, as_node=<the node that writes messages>)` (`"model"` for `create_agent`, the supervisor node for a custom team); **Pydantic AI** / **OpenAI Agents SDK** / **Vercel AI SDK** rewrite the in-memory per-session history list (`ModelMessage`s / input-dicts / `ModelMessage`s) the adapter feeds back each turn; **Microsoft Agent Framework** rewrites the `AgentSession`'s `state["in_memory"]["messages"]` list in place. Reuse the framework's model builder for a **tool-less summarizer** with a generic "compress this conversation, preserve goals/facts/decisions/next-steps, terse notes, don't invent" system prompt. Wire it in the TUI as a `@work` worker (`compact_conversation`) behind a `_compact()` guard that refuses while `self._busy`; on success call a new **`_reset_tokens()`** helper (zero `_tok_in/out/cache` + `_ctx_pct`, re-render) so `ctx%` visibly drops — and call that same helper from `_new_conversation`, which otherwise leaves the counters climbing across a "new" conversation (a latent bug). **Palette placement matters:** put the `("/compact", …)` entry **immediately after `/config`** in `_COMMANDS` — `/compact` shares the `/co` prefix with `/config`, and keeping `/clear` first among `/c*` (and `/config` first among `/co*`) preserves the prefix-palette tests; a `/co→/config` test must move to `/con`. **Not universal:** a framework that rebuilds a **stateless** agent per turn and never replays prior turns into the prompt (e.g. the CrewAI scaffold) has no growing context to compact — omit `/compact` there and say why in the README rather than shipping a no-op.
- **Automatic compaction for non-TUI callers.** `/compact` is a TUI command, but headless runs, the eval harness, bots, and any service embedding `run_turn` also accumulate context — give them the same benefit by moving the *trigger* into the shared turn pipeline. Gate it on an env var so default behavior is unchanged: `AGENT_AUTO_COMPACT` = a fraction of the context window (e.g. `0.85`; unset/non-numeric/outside `(0,1]` → off). Track the **previous turn's input tokens per session** in a module-level `_last_input: dict[str,int]` (set it at the end of `run_turn` from the same `tokens_in` total the `usage` event uses; clear it in `reset_session`). At the **top of `run_turn`** — after any recalled-memory status, before the model/graph runs — if enabled and `_last_input.get(session_id,0) >= context_cap(model)*frac`, `await compact_session(...)`, zero the counter, and `yield AgentEvent("status", "auto-compacted N older message(s) …")`. Using the *prior* turn's measured input (not a pre-turn estimate) keeps it accurate and simple: once a turn crosses the threshold the next turn compacts first. Fake mode reports 0 tokens so it never fires in tests naturally — test it by seeding `_last_input[sid]` high with the env set and asserting the status appears (and by asserting it does **not** with the env unset). This is the answer to "add compaction to non-TUI agents" — one hook in `run_turn`, every interface benefits.

## § Rich — lightweight streaming REPL

For "nice terminal output" without a full TUI (`rich>=13`):

```python
# src/<pkg>/main.py
import asyncio
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from .adapter import run_turn

console = Console()

async def main():
    while (msg := console.input("[bold cyan]you ›[/] ").strip()) not in {"exit", "quit", ""}:
        buf = ""
        with Live(console=console, refresh_per_second=12) as live:
            async for ev in run_turn(msg, "repl"):
                if ev.kind == "token":
                    buf += ev.text
                    live.update(Markdown(buf))
                elif ev.kind == "status":
                    console.log(ev.text)
                elif ev.kind == "final":
                    live.update(Markdown(ev.text or buf))
                elif ev.kind == "error":
                    console.print(f"[red]error:[/] {ev.text}")

if __name__ == "__main__":
    asyncio.run(main())
```

## § CLI — one-shot command (non-TUI default for batch tasks)

`typer>=0.12`:

```python
# src/<pkg>/main.py
import asyncio
import typer
from .adapter import run_turn

app = typer.Typer()

@app.command()
def run(prompt: str, session: str = "cli"):
    """Run one agent turn and print the result."""
    async def go() -> str:
        final = ""
        async for ev in run_turn(prompt, session):
            if ev.kind == "status":
                typer.echo(f"• {ev.text}", err=True)
            elif ev.kind == "final":
                final = ev.text
            elif ev.kind == "error":
                raise typer.Exit(code=1)
        return final
    typer.echo(asyncio.run(go()))

if __name__ == "__main__":
    app()
```

## § API — FastAPI service with SSE streaming

`fastapi>=0.115`, `uvicorn`:

```python
# src/<pkg>/main.py
import json
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from .adapter import run_turn

app = FastAPI()

class TurnRequest(BaseModel):
    message: str
    session_id: str = "default"

@app.post("/chat")
async def chat(req: TurnRequest):
    async def sse():
        async for ev in run_turn(req.message, req.session_id):
            yield f"data: {json.dumps({'kind': ev.kind, 'text': ev.text})}\n\n"
    return StreamingResponse(sse(), media_type="text/event-stream")

# run: uvicorn <pkg>.main:app
```

## § Library — importable package

Expose a minimal facade in `__init__.py`; no interface code:

```python
# src/<pkg>/__init__.py
from .adapter import run_turn

async def ask(message: str, session_id: str = "default") -> str:
    async for ev in run_turn(message, session_id):
        if ev.kind == "final":
            return ev.text
        if ev.kind == "error":
            raise RuntimeError(ev.text)
    raise RuntimeError("stream ended without final event")
```

## Verification checklist (all interfaces)

1. Offline smoke test from the framework guide passes (`pytest tests/`).
2. Headless: `python -m <pkg>.main --prompt "hi" --fake` prints a deterministic final answer, exit 0, offline.
3. Textual: `python -m <pkg>.main --once "hi"` exits cleanly after one round-trip (fake mode when no key is set).
4. CLI: `python -m <pkg>.main "hi"` prints a final answer.
5. API: `curl -N -X POST localhost:8000/chat -d '{"message":"hi"}' -H 'content-type: application/json'` streams events.
6. Textual console: the status bar shows tokens + `ctx %` and a spinner while busy; Esc cancels a turn; a message sent mid-turn is queued then delivered; `/copy`, `/export`, `/hotkeys`, `/theme`, `/model`, and the modal `/resume` work; `@file` completes workspace files. (These belong to the Textual "rich agent console" upgrade — not the bare §Rich `Live` REPL.)
7. Flat transcript: the user's turn renders as a full-width flat bar (`User (Click to Copy):`) and the agent reply as a plain `Agent: (Xs)` entry — **not** a right-aligned rounded pill or a `● Agent` header (see Console refinements); the block widgets carry `margin: 1 0 1 0` so a status line never butts flush against a bubble. Reflow does not crash (guards the `_update_content` re-render hook).
