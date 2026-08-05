# langgraph-agent

A minimal, complete LangGraph agent scaffold: a ReAct tool-calling agent with
in-memory conversational checkpointing, a Textual chat TUI, a headless CLI
mode, an offline deterministic fake mode, and a generic eval harness.

## Layout

```
├── src/langgraph_agent/
│   ├── events.py      # AgentEvent contract shared by all interfaces
│   ├── adapter.py     # run_turn(): framework -> AgentEvent stream
│   ├── graph.py       # build_graph(fake=False) -> compiled graph + MemorySaver
│   ├── tools.py       # demo tools (word_count, current_date)
│   ├── tui.py         # Textual chat app
│   └── main.py        # CLI entry (argparse): TUI / --prompt / --fake / --session
├── tests/test_smoke.py
└── eval/              # evaluate.py + dataset.jsonl
```

## Setup

Uses [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install -e ".[dev]"
```

> Don't move a populated `.venv` — recreate it at the new location (moving a
> venv can segfault native deps at runtime).

## Configure a model

Copy `.env.example` to `.env` and fill in (loaded via python-dotenv):

- **Cloud (OpenAI):** set `OPENAI_API_KEY`; optionally `OPENAI_MODEL`
  (default `gpt-4.1-mini`).
- **Local LLM (llama.cpp / Ollama / LM Studio):** set `OPENAI_API_BASE` to the
  server's OpenAI-compatible endpoint (e.g. `http://localhost:11434/v1`) and
  `OPENAI_MODEL` to the served model id. `OPENAI_API_KEY` defaults to `dummy`
  when a base URL is set.
- **No model at all:** pass `--fake` anywhere — a deterministic in-process
  graph replies with a `FAKE-OK` marker, fully offline.

## Usage

```bash
langgraph-agent                          # chat TUI
langgraph-agent --fake                   # chat TUI, offline fake model
langgraph-agent --prompt "hi"            # headless: answer -> stdout, status -> stderr
langgraph-agent --prompt "hi" --fake     # headless, offline
langgraph-agent --session work           # separate conversation thread
langgraph-agent --resume work            # reopen session "work" in the TUI (replays it)
langgraph-agent --list-sessions          # list saved sessions and exit
python -m langgraph_agent.main --prompt "hi" --fake   # equivalent module form
```

## TUI

Your message renders as a right-aligned rounded bubble (click it to copy) and
each agent reply as a left `● Agent` bubble with a Markdown body; the input row
carries a `❯` prompt marker.

The chat TUI is a small agent console: a top config bar shows the endpoint,
model, mode (FAKE/live), and session; every tool call the agent makes appears
as a collapsible panel titled `🛠 [Agent] tool ✅ (1.2s)` (expand for args +
result), and the model's reasoning renders as a collapsible `💭 thinking`
panel (toggle with `/toggle_thinking`). A status bar above the input shows
`model · provider · ctx N% of CAP · in/out tok`, plus a spinner + elapsed timer while
a turn runs and a queued count. Type `/` for the command palette (↑/↓ select,
Tab/→ fill, Enter run); ↑/↓ with it closed recall prompt history. **Esc**
cancels the running turn; typing while a turn runs **queues** the message
(**Alt+↑** restores it); **Ctrl+O**/**Ctrl+T** collapse or expand all tool /
thinking panels. Commands: `/new` (new conversation), `/clear`, `/sessions`,
`/resume [NAME]` (a picker with no name), `/model [NAME]` (switch model for the
next query; a picker with no name), `/config`, `/compact` (summarize older turns
to shrink the running context — or set `AGENT_AUTO_COMPACT` to do it
automatically, see below), `/toggle_thinking`, `/copy`,
`/export NAME.html|NAME.jsonl`, `/hotkeys`, `/theme`, `/help`, `/quit`.
Conversations persist a transcript, so `/sessions` (or `--list-sessions`) lists
them and `/resume NAME` (or `--resume NAME`) replays one. (The fake graph has
no tools, so tool panels only appear against a real model; the reasoning panel
shows in fake mode too.)

## Automatic context compaction (any interface)

`/compact` is a TUI command, but the same summarize-and-shrink runs in the
shared turn pipeline, so headless runs, the eval harness, and any service
embedding `run_turn` get it too. Set `AGENT_AUTO_COMPACT` to a fraction of the
context window (e.g. `0.85`) and `run_turn` compacts before a turn once the
previous turn's input reached that fraction (emitting a `status` event). Unset
(default) it never fires. Applies per long-running process/session; a fresh
one-shot has no prior turn to measure.

## Tests (offline)

```bash
uv run pytest tests/ -q      # or: python -m pytest tests/ -q  (venv activated)
```

Covers: adapter event round-trip, tool_start/tool_end pairing against a
scripted tool-calling graph, TUI round-trip via the Textual pilot, and
checkpointer wiring (same `thread_id` accumulates message history).

## Eval

```bash
python eval/evaluate.py --fake    # offline plumbing run (FAKE-OK item scores 1.0)
python eval/evaluate.py           # against your configured real model
python eval/ci_gate.py --min-score 0.8   # fail if the mean score regresses (CI)
```

Dataset lines are `{"query", "eval_type", "criteria": [...]}` with four scorers:
`contains` / `regex` (match stdout), `trajectory` (assert which tools were
called — `criteria: [{"tool", "weight"}]`, optional `"ordered": true`), and
`llm_judge` (a stronger cross-family judge model; `EVAL_JUDGE_MODEL`, default
`gpt-4.1`). The harness runs each turn with `--trace` to capture the tool
trajectory. Results append to `eval/results.jsonl`; `.github/workflows/eval.yml`
wires an offline PR gate + an opt-in live gate.

## Tracing (optional)

```bash
uv pip install -e '.[tracing]'
AGENT_TRACING=1 OTEL_EXPORTER_OTLP_ENDPOINT=<collector>/v1/traces \
  langgraph-agent --prompt "..."
```

`tracing.py` emits OpenTelemetry GenAI spans (agent turn + per-tool) from the
event stream — no-op unless enabled. Point OTLP at Langfuse / LangSmith / Arize
Phoenix / any collector, or use native LangSmith via `LANGSMITH_TRACING=true`.
Token counts and USD cost show in the TUI status bar and the headless usage
line. See `references/observability-guide.md`.

## Deploy

A `Dockerfile` ships for headless/service use (the TUI is interactive — don't containerize it):

```bash
docker build -t langgraph-agent .
docker run --rm -e OPENAI_API_KEY=sk-... langgraph-agent --prompt "hello"
docker run --rm langgraph-agent --prompt "hi" --fake     # no key needed
```

Secrets come from env at run time (`.env` is excluded from the image). To serve
over HTTP, add the FastAPI layer from `references/interface-guide.md` § API. See
`references/deployment-guide.md`.

## Customization points

- **Tools** — add typed, docstring'd functions to `tools.py` and list them in
  `TOOLS`; the ReAct agent picks them up automatically.
- **System prompt / model** — `SYSTEM_PROMPT` and `_build_real_graph()` in
  `graph.py` (swap `ChatOpenAI` for `langchain-anthropic` etc.).
- **Control flow** — replace `create_agent` with a custom
  `StateGraph` (branching, loops, human-in-the-loop `interrupt`) while keeping
  the same `build_graph()` signature; nothing else changes.
- **Persistence** — swap `MemorySaver` for `SqliteSaver`
  (`langgraph-checkpoint-sqlite`) to survive restarts.
- **Interface** — everything consumes `adapter.run_turn`; add an API server or
  REPL beside `tui.py` without touching graph code.

## Signing in

Credentials come from `.env` by default. To switch provider or model without
editing it or restarting:

```bash
python -m langgraph_agent.main --login openai        # prompts for the key (echo off), stores it 0600
python -m langgraph_agent.main --login               # list what's stored; the active one is marked
python -m langgraph_agent.main --logout              # stop using it (stays stored — logging back in is free)
python -m langgraph_agent.main --logout openai       # delete it
```

In the interactive UI the same thing is `/login`, `/logout`, and `/config`
(which names where the effective endpoint came from).

Resolution is **explicit argument → stored credential → `OPENAI_*` env**, so an
agent configured purely through `.env` is unaffected. A stored credential
supplies its endpoint and key together — never one from the store and the other
from the environment. If its key is indirect (`$VAR`, `!cmd`) and resolves to
nothing, the agent uses a placeholder rather than reaching for `OPENAI_API_KEY`,
and `/config` marks the credential `key unresolved` so the cause is visible
instead of arriving as an opaque 401.

Stored secrets are masked in anything the agent prints — error lines, the
transcript, `/export`, headless stderr — since provider SDKs echo the key back
in some failure modes.
