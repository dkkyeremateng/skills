# langgraph-supervisor-agent

A **worked multi-agent (supervisor) example** on LangGraph: a supervisor routes a
request to a **researcher** (owns a `web_search` tool) and then a **writer**
(no tools), returning to the supervisor after each step until the answer is done.
It's the reference for the patterns the skill treats as make-or-break for
multi-agent (references/prompting-guide.md): explicit delegation routing, tool
separation, data-flow propagation, and anti-looping/stop-criteria prompts —
plus a Textual TUI, headless CLI, an offline deterministic fake, and the eval
harness. The single-agent starting point is `examples/langgraph-agent/`.

```
START ─▶ supervisor ─▶ researcher (web_search) ─▶ supervisor ─▶ writer ─▶ supervisor ─▶ done
```

Every event is attributed to its agent (`agent` field) with a `depth`
(supervisor 0, specialists 1) the TUI indents. In `--fake` mode the whole path
runs offline: the researcher makes a scripted `web_search` call and the writer
produces a `FAKE-OK` report — so even trajectory eval passes with no key.

## Layout

```
├── src/langgraph_supervisor_agent/
│   ├── events.py      # AgentEvent contract shared by all interfaces
│   ├── adapter.py     # run_turn(): astream(updates) -> per-agent AgentEvent stream
│   ├── graph.py       # build_graph(): supervisor + researcher + writer team
│   ├── prompts.py     # the three role prompts (routing / tool sep / anti-loop / stop)
│   ├── tools.py       # web_search — owned only by the researcher
│   ├── tui.py         # Textual chat app
│   └── main.py        # CLI entry (argparse): TUI / --prompt / --fake / --session
├── tests/test_smoke.py
└── eval/              # evaluate.py + ci_gate.py + dataset.jsonl (forces each edge)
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
langgraph-supervisor-agent                          # chat TUI
langgraph-supervisor-agent --fake                   # chat TUI, offline fake model
langgraph-supervisor-agent --prompt "hi"            # headless: answer -> stdout, status -> stderr
langgraph-supervisor-agent --prompt "hi" --fake     # headless, offline
langgraph-supervisor-agent --session work           # separate conversation thread
langgraph-supervisor-agent --resume work            # reopen session "work" in the TUI (replays it)
langgraph-supervisor-agent --list-sessions          # list saved sessions and exit
python -m langgraph_supervisor_agent.main --prompt "hi" --fake   # equivalent module form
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
to shrink the running context), `/toggle_thinking`, `/copy`,
`/export NAME.html|NAME.jsonl`, `/hotkeys`, `/theme`, `/help`, `/quit`.
Conversations persist a transcript, so `/sessions` (or `--list-sessions`) lists
them and `/resume NAME` (or `--resume NAME`) replays one. (The fake graph has
no tools, so tool panels only appear against a real model; the reasoning panel
shows in fake mode too.)

## Automatic context compaction (any interface)

`/compact` is a TUI command, but compaction is also available to any caller of
`run_turn` — headless runs, evals, embedding services — via an env-gated
threshold. Set `AGENT_AUTO_COMPACT` to a fraction of the context window (e.g.
`0.85`) and `run_turn` summarizes older turns *before* the next turn once the
prior turn's input reached that fraction, emitting a `status` event noting how
much was compacted. Unset (the default) leaves behavior unchanged. This tracks
per long-running process (the last turn's input token count per session), so it
bounds context over a conversation rather than acting on a single one-shot turn.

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
  langgraph-supervisor-agent --prompt "..."
```

`tracing.py` emits OpenTelemetry GenAI spans (agent turn + per-tool) from the
event stream — no-op unless enabled. Point OTLP at Langfuse / LangSmith / Arize
Phoenix / any collector, or use native LangSmith via `LANGSMITH_TRACING=true`.
Token counts and USD cost show in the TUI status bar and the headless usage
line. See `references/observability-guide.md`.

## Deploy

A `Dockerfile` ships for headless/service use (the TUI is interactive — don't containerize it):

```bash
docker build -t langgraph-supervisor-agent .
docker run --rm -e OPENAI_API_KEY=sk-... langgraph-supervisor-agent --prompt "hello"
docker run --rm langgraph-supervisor-agent --prompt "hi" --fake     # no key needed
```

Secrets come from env at run time (`.env` is excluded from the image). To serve
over HTTP, add the FastAPI layer from `references/interface-guide.md` § API. See
`references/deployment-guide.md`.

## Customization points

- **Specialists** — add or rename team members in `graph.py`: give each a node,
  a routing value in the supervisor's conditional-edge map, an entry in the
  supervisor prompt's `<Delegation Routing>`, and (if it needs one) its own tool
  list. **Keep the edge map, the routing values, and the prompt names identical**
  — a mismatch silently mis-routes (checklist.md §4).
- **Tools** — `tools.py`; attach each tool only to the specialist that needs it
  (`RESEARCHER_TOOLS`). Withholding a specialist's tools from the supervisor is
  what forces delegation (prompting-guide.md §3). Replace the `web_search` stub
  with a real search (Tavily/Brave/an MCP server).
- **Prompts** — `prompts.py`: the supervisor's routing block, and the workers'
  anti-looping/stop-criteria blocks, are load-bearing (prompting-guide.md §2,5,6).
- **Model** — `_real_team()` in `graph.py` (swap `ChatOpenAI` for
  `langchain-anthropic`, etc.). The supervisor routes via structured output.
- **Persistence** — swap `MemorySaver` for `SqliteSaver` to survive restarts.
- **Interface** — everything consumes `adapter.run_turn`; add an API server or
  REPL beside `tui.py` without touching the graph.

## Signing in

Credentials come from `.env` by default. To switch provider or model without
editing it or restarting:

```bash
python -m langgraph_supervisor_agent.main --login openai        # prompts for the key (echo off), stores it 0600
python -m langgraph_supervisor_agent.main --login               # list what's stored; the active one is marked
python -m langgraph_supervisor_agent.main --logout              # stop using it (stays stored — logging back in is free)
python -m langgraph_supervisor_agent.main --logout openai       # delete it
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
