# openai-agents-agent

Single-agent chat scaffold on the [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/)
(`openai-agents`) with a Textual TUI, a headless CLI mode, an offline fake
model, and a subprocess eval harness.

> The OpenAI Agents SDK is a lightweight, production-minded framework (the
> successor to the experimental Swarm): agents, handoffs, guardrails, sessions,
> and built-in tracing. This scaffold's `--fake` mode is a tiny offline `Model`
> implementation, so tests and CI need no API key. The SDK's own tracing
> uploads to OpenAI and is disabled here in favor of the scaffold's
> OpenTelemetry layer.

## Setup

Uses [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install -e ".[dev]"
cp .env.example .env   # then fill in your model config
```

> Don't move a populated `.venv` — recreate it at the new location (moving a
> venv can segfault native deps at runtime).

## Model configuration

Config is read from the environment (`.env` is loaded automatically by the CLI):

| Variable          | Meaning                                          | Default        |
| ----------------- | ------------------------------------------------ | -------------- |
| `OPENAI_MODEL`    | model name                                       | `gpt-4.1-mini` |
| `OPENAI_API_KEY`  | API key                                          | — (`dummy` when `OPENAI_API_BASE` is set) |
| `OPENAI_API_BASE` | OpenAI-compatible base URL for local endpoints   | unset (OpenAI cloud) |

**Cloud (OpenAI):** set `OPENAI_API_KEY` only.

**Local LLM (llama.cpp / Ollama / LM Studio) or a hosted proxy (OpenRouter,
Together, Groq, vLLM serve):** set `OPENAI_API_BASE` to the server's
OpenAI-compatible endpoint, e.g.

```bash
OPENAI_API_BASE=http://localhost:11434/v1
OPENAI_MODEL=qwen3:8b
```

The key defaults to `dummy` when `OPENAI_API_BASE` is set (local servers ignore
it). With `OPENAI_API_BASE` set the agent uses `OpenAIChatCompletionsModel` over a custom `AsyncOpenAI` client — no per-model
capability declaration is needed.

## Usage

```bash
openai-agents-agent                          # Textual chat TUI
openai-agents-agent --prompt "hi"            # headless: status→stderr, answer→stdout
openai-agents-agent --prompt "hi" --fake     # deterministic offline fake client
openai-agents-agent --fake                   # TUI against the fake client
openai-agents-agent --session mychat         # session id (default "cli")
openai-agents-agent --resume mychat          # reopen session "mychat" in the TUI (replays it)
openai-agents-agent --list-sessions          # list saved sessions and exit
openai-agents-agent --no-thinking            # start with the reasoning trace off
```

(Equivalent: `python -m openai_agents_agent.main ...`.) The fake mode uses a small
offline `Model` (`_FakeModel` in `agents.py`) that streams a canned `FAKE-OK`
reply through the real `Runner` loop — no network, no keys.

## TUI

Your message renders as a right-aligned rounded bubble (click it to copy) and
the agent reply as a left `● assistant` bubble with a Markdown body that
**streams token by token**, stamped with a run duration when it completes; the
input row carries a `❯` prompt marker.

The TUI shows a config bar (endpoint · model · mode · session) at the top and
renders each tool call as a collapsible panel titled `🛠 [assistant] tool ✅
(1.2s)` (expand for arguments + result; click a collapsed panel to open it); the
model's reasoning renders as a collapsible `💭 thinking` panel. A status bar
above the input shows `model · provider · ctx N% of CAP · in/out tok · $cost · thinking
on/off`, plus a spinner + elapsed timer while a turn runs and a queued count; the
`thinking` indicator flips live when you toggle it. Type `/` for the command
palette (↑/↓ select, Tab/→ fill, Enter run); ↑/↓ with it closed recall prompt
history. **Esc** cancels the running turn; typing while a turn runs **queues**
the message (**Alt+↑** restores it); **PgUp/PgDn**, **Shift+↑/↓**, and the mouse
wheel scroll the log; **Ctrl+O**/**Ctrl+T** collapse or expand all tool /
thinking panels. Commands: `/new` (new conversation), `/clear`, `/sessions`,
`/resume [NAME]` (a picker with no name), `/model [NAME]` (switch model for the
next query; a picker with no name), `/config`, `/compact` (summarize older turns
to shrink the running context), `/toggle_thinking` (disable/enable
the reasoning trace for the next query), `/copy`, `/export NAME.html|NAME.jsonl`,
`/hotkeys`, `/theme`, `/help`, `/quit`. Conversations persist a transcript, so
`/sessions` (or `--list-sessions`) lists them and `/resume NAME` (or `--resume
NAME`) replays one.

## Automatic context compaction (any interface)

`/compact` is a TUI command, but the same summarize-older-turns behavior is
available to every `run_turn` caller — headless CLI, the eval harness, bots,
services — via the `AGENT_AUTO_COMPACT` env var. Set it to a fraction of the
context window (e.g. `AGENT_AUTO_COMPACT=0.85`): once a turn's input reaches that
fraction, `run_turn` compacts *before* the next turn and emits a `status` event
noting how many messages were summarized. Unset (the default) leaves behavior
unchanged. It tracks the last turn's input size per long-running process, so it
applies across a session's turns rather than a single one-shot invocation.

## Tests

```bash
uv run pytest tests/ -q      # or: python -m pytest tests/ -q  (venv activated)     # fully offline
```

## Eval

```bash
python eval/evaluate.py --fake   # offline plumbing run
python eval/evaluate.py          # real model, needs API config
python eval/ci_gate.py --min-score 0.8   # fail on score regression (CI)
```

Reads `eval/dataset.jsonl` (`{"query", "eval_type", "criteria": [...]}`) with four
scorers: `contains` / `regex` (match stdout), `trajectory` (assert which tools
were called — `criteria: [{"tool", "weight"}]`, optional `"ordered": true`), and
`llm_judge` (a stronger cross-family judge; `EVAL_JUDGE_MODEL`, default `gpt-4.1`).
Each query runs through the CLI with `--trace` to capture the tool trajectory;
scores append to `eval/results.jsonl`. In `--fake` mode the model returns a fixed
`FAKE-OK` answer, so content items score 0 offline by design — replace the
dataset with cases for your own agent, and gate CI live via
`.github/workflows/eval.yml`.

## Tracing (optional)

```bash
uv pip install -e '.[tracing]'
AGENT_TRACING=1 OTEL_EXPORTER_OTLP_ENDPOINT=<collector>/v1/traces \
  openai-agents-agent --prompt "..."
```

`tracing.py` emits OpenTelemetry GenAI spans (agent turn + per-tool) from the
event stream — no-op unless enabled. Point OTLP at Langfuse / LangSmith / Arize
Phoenix / any collector (the SDK's own OpenAI tracing dashboard is disabled here). Token
counts and USD cost show in the TUI status bar and the headless usage line. See
`references/observability-guide.md`.

## Deploy

A `Dockerfile` ships for headless/service use (the TUI is interactive — don't containerize it):

```bash
docker build -t openai-agents-agent .
docker run --rm -e OPENAI_API_KEY=sk-... openai-agents-agent --prompt "hello"
docker run --rm openai-agents-agent --prompt "hi" --fake    # no key needed
```

Secrets come from env at run time (`.env` is excluded from the image). To serve
over HTTP, add the FastAPI layer from `references/interface-guide.md` § API. See
`references/deployment-guide.md`.

## Customization points

- **`src/openai_agents_agent/agents.py`** — instructions, model wiring, the tool
  list, and the offline `_FakeModel`. Add `handoffs=[...]` for multi-agent
  delegation, `output_type=` for structured output, or guardrails (see
  `references/openai-agents-guide.md`).
- **`src/openai_agents_agent/tools.py`** — replace the demo tools (`word_count`,
  `current_date`) with your domain tools: plain functions with docstrings and
  type hints, wrapped by `function_tool(...)` in `agents.py`.
- **`src/openai_agents_agent/adapter.py`** — the only file that knows the SDK's
  `Runner.run_streamed` event types; maps them onto the shared `AgentEvent`
  contract consumed by every interface.
- **`src/openai_agents_agent/tui.py`** — Textual app; add sidebars, tabs, or
  modals per `references/interface-guide.md`.
- **`eval/dataset.jsonl`** — evaluation cases for your own agent behavior.

## Signing in

Credentials come from `.env` by default. To switch provider or model without
editing it or restarting:

```bash
python -m openai_agents_agent.main --login openai        # prompts for the key (echo off), stores it 0600
python -m openai_agents_agent.main --login               # list what's stored; the active one is marked
python -m openai_agents_agent.main --logout              # stop using it (stays stored — logging back in is free)
python -m openai_agents_agent.main --logout openai       # delete it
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
