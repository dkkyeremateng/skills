# crewai-agent

Two-agent sequential CrewAI crew — a **Senior Research Analyst** researches a
topic, then a **Technical Writer** summarizes it (the writer task consumes the
research task's output as context). Ships with a Textual chat TUI, a headless
CLI mode, an offline deterministic fake model, and a JSONL eval harness.

## Setup

Uses [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.13            # Python >= 3.10 (< 3.14 for crewai 1.x)
uv pip install -e ".[dev]"
cp .env.example .env             # then fill in the variables you need
```

> Don't move a populated `.venv` — recreate it at the new location (moving a
> venv can segfault native deps at runtime).

## Model configuration

Configuration is env-driven (loaded from `.env` via python-dotenv):

| Variable | Meaning |
| --- | --- |
| `OPENAI_MODEL` | Model name. Default: `gpt-4.1-mini`. |
| `OPENAI_API_KEY` | API key. Defaults to `dummy` when `OPENAI_API_BASE` is set. |
| `OPENAI_API_BASE` | Optional OpenAI-compatible endpoint (local server or hosted proxy). |

**Cloud (OpenAI):** set `OPENAI_API_KEY` only.

**Local LLM (llama.cpp / Ollama / LM Studio):**

```bash
OPENAI_API_BASE=http://localhost:11434/v1
OPENAI_MODEL=qwen2.5:7b-instruct
```

When `OPENAI_API_BASE` is set, the LLM is built with `provider="openai"` (native
OpenAI SDK path, no model-catalog validation) and no real key is required.

## Usage

```bash
# Interactive chat TUI
.venv/bin/crewai-agent                        # or: python -m crewai_agent.main

# Headless one-shot: status -> stderr, final answer -> stdout
.venv/bin/crewai-agent --prompt "rust borrow checker"

# Deterministic offline mode (no API key, no network) — works with both modes
.venv/bin/crewai-agent --prompt "hi" --fake
.venv/bin/crewai-agent --fake

# Named session (headless defaults to "cli"; the TUI uses an ephemeral id)
.venv/bin/crewai-agent --prompt "hi" --session demo

# Resume / list saved sessions
.venv/bin/crewai-agent --resume demo
.venv/bin/crewai-agent --list-sessions
```

## TUI

Your message renders as a right-aligned rounded bubble (click it to copy) and
each agent reply as a left `● Agent` bubble with a Markdown body; the input row
carries a `❯` prompt marker.

The interactive console shows a config bar (endpoint · model · FAKE/live mode ·
session) and an activity log where every tool call renders as a collapsible
panel titled `🛠 [Agent] tool ✅ (1.2s)` (expand for args + result, sourced from
`crewai_event_bus` tool-usage events), and the model's reasoning renders as a
collapsible `💭 thinking` panel (toggle with `/toggle_thinking`). A status bar
above the input shows `model · provider · ctx N% of CAP · in/out tok`, plus a spinner
+ elapsed timer while a turn runs and a queued count. Type `/` for the command
palette (↑/↓ select, Tab/→ fill, Enter run); ↑/↓ with it closed recall prompt
history. **Esc** cancels the running turn; typing while a turn runs **queues**
the message (**Alt+↑** restores it); **Ctrl+O**/**Ctrl+T** collapse or expand
all tool / thinking panels. Commands: `/new` (new conversation), `/clear`,
`/sessions`, `/resume [NAME]` (a picker with no name), `/model [NAME]` (switch
model for the next query; a picker with no name), `/config`,
`/toggle_thinking`, `/copy`, `/export NAME.html|NAME.jsonl`, `/hotkeys`,
`/theme`, `/help`, `/quit`. Conversations persist a transcript, so `/sessions`
(or `--list-sessions`) lists them and `/resume NAME` (or `--resume NAME`)
replays one.

> **No `/compact` here (by design).** The other scaffolds offer a `/compact`
> command that summarizes older turns to shrink the running model context. CrewAI
> builds a **fresh, stateless crew every turn** and feeds it only the current
> message (plus optional long-term memory) — prior turns are never replayed into
> the prompt, so there is no growing context to compact. The transcript is for
> display/replay only. If you rearchitect this scaffold to thread prior turns into
> `kickoff`, add `/compact` then.

## Tests

```bash
.venv/bin/uv run pytest tests/ -q      # or: python -m pytest tests/ -q  (venv activated)     # fully offline, no API keys needed
```

## Eval

```bash
.venv/bin/python eval/evaluate.py --fake  # offline plumbing run
.venv/bin/python eval/evaluate.py         # real model, scores dataset.jsonl
.venv/bin/python eval/ci_gate.py --min-score 0.8  # fail on score regression (CI)
```

Each `eval/dataset.jsonl` line is `{"query", "eval_type", "criteria": [...]}` with
four scorers: `contains` / `regex` (match stdout), `trajectory` (assert which
tools were called — `criteria: [{"tool", "weight"}]`, optional `"ordered": true`),
and `llm_judge` (a stronger cross-family judge; `EVAL_JUDGE_MODEL`, default
`gpt-4.1`). Results append to `eval/results.jsonl`; `.github/workflows/eval.yml`
wires an offline PR gate + opt-in live gate.

## Tracing (optional)

```bash
uv pip install -e '.[tracing]'
AGENT_TRACING=1 OTEL_EXPORTER_OTLP_ENDPOINT=<collector>/v1/traces \
  crewai-agent --prompt "..."
```

`tracing.py` emits OpenTelemetry GenAI spans (crew turn + per-tool) from the
event stream — no-op unless enabled. Point OTLP at Langfuse / LangSmith / Arize
Phoenix / any collector. Token counts and USD cost show in the TUI status bar
and the headless usage line. See `references/observability-guide.md`.

## How fake mode works

`--fake` swaps both agents' LLM for `FakeLLM` (`src/crewai_agent/crew.py`), a
subclass of `crewai.BaseLLM` whose `call()` returns a deterministic
ReAct-formatted answer containing `FAKE-OK`. The real crew machinery —
`kickoff()`, the sequential process, the agent executor, task-context passing —
still runs; only the network call is replaced.

## Deploy

A `Dockerfile` ships for headless/service use (the TUI is interactive — don't containerize it):

```bash
docker build -t crewai-agent .
docker run --rm -e OPENAI_API_KEY=sk-... crewai-agent --prompt "hello"
docker run --rm crewai-agent --prompt "hi" --fake        # no key needed
```

Secrets come from env at run time (`.env` is excluded from the image). To serve
over HTTP, add the FastAPI layer from `references/interface-guide.md` § API. See
`references/deployment-guide.md`.

## Customization points

- **Agents & tasks** — `src/crewai_agent/crew.py`: change roles, goals,
  backstories, task descriptions (templated on `{topic}`), or add a third
  agent/task to the sequential pipeline.
- **Tools** — `src/crewai_agent/tools.py`: replace the demo `word_count` /
  `current_date` tools with real ones (`@tool` from `crewai.tools`).
- **Event mapping** — `src/crewai_agent/adapter.py`: per-turn handlers on
  `crewai.events.crewai_event_bus` already surface tool calls as
  `tool_start`/`tool_end` events; subscribe to more event types (LLM calls,
  agent lifecycle) the same way.
- **UI** — `src/crewai_agent/tui.py`: add a `Markdown` widget for the final
  answer, a sidebar, etc. The adapter contract (`AgentEvent` stream) stays
  the same.

## Notes

- Crew `memory` is disabled so no embedding calls happen; telemetry and
  CrewAI's first-run trace prompt are opted out in `crewai_agent/__init__.py`
  (`CREWAI_DISABLE_TELEMETRY`, `OTEL_SDK_DISABLED`, `CREWAI_TESTING`), keeping
  offline runs network-silent.
- CrewAI crews are single-shot pipelines: each turn builds a fresh crew;
  `--session` names the conversation but carries no framework state.

## Signing in

Credentials come from `.env` by default. To switch provider or model without
editing it or restarting:

```bash
python -m crewai_agent.main --login openai        # prompts for the key (echo off), stores it 0600
python -m crewai_agent.main --login               # list what's stored; the active one is marked
python -m crewai_agent.main --logout              # stop using it (stays stored — logging back in is free)
python -m crewai_agent.main --logout openai       # delete it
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
