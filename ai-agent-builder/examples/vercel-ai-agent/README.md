# vercel-ai-agent

Single-agent chat scaffold on the [Vercel AI SDK](https://ai-sdk.dev) (`ai` 7.x)
with a **streaming REPL**, a headless CLI mode, an offline fake model, and a
subprocess eval harness. This is the TypeScript track of the agent-builder
skill; the Python scaffolds ship a Textual TUI, but the TS scaffold delivers an
idiomatic streaming REPL instead (a full terminal UI in TS isn't worth the
maintenance vs. the battle-tested Python one).

> The Vercel AI SDK is the most widely adopted TS AI SDK: model-agnostic,
> `streamText().fullStream` gives typed stream parts, and `MockLanguageModelV4`
> (from `ai/test`) powers this scaffold's hermetic `--fake` mode.

## Setup

```bash
npm install
cp .env.example .env   # then fill in your model config
```

## Model configuration

Config comes from the environment (`.env` is loaded via `dotenv`):

| Variable          | Meaning                                        | Default        |
| ----------------- | ---------------------------------------------- | -------------- |
| `OPENAI_MODEL`    | model name                                     | `gpt-4.1-mini` |
| `OPENAI_API_KEY`  | API key                                        | — (`dummy` when `OPENAI_API_BASE` is set) |
| `OPENAI_API_BASE` | OpenAI-compatible base URL for local endpoints | unset (OpenAI cloud) |

**Cloud (OpenAI):** set `OPENAI_API_KEY`. **Local / proxy** (llama.cpp, Ollama,
LM Studio, OpenRouter, Together, Groq, vLLM): set `OPENAI_API_BASE` to the
server's `/v1` endpoint; the key defaults to `dummy`. `createOpenAI({ baseURL })`
takes the URL directly.

## Usage

```bash
npm run dev                                    # interactive streaming REPL (tsx)
npm run dev -- --prompt "hi"                   # headless: status→stderr, answer→stdout
npm run dev -- --prompt "hi" --fake            # deterministic offline fake model (no key)
npm run dev -- --fake                          # REPL against the fake model
npm run dev -- --session mychat                # session id (default "cli")
npm run dev -- --no-thinking                   # start with the reasoning trace off
npm run dev -- --list-sessions                 # list saved sessions and exit
npm run build && node dist/main.js --prompt hi # compiled entry
```

In the REPL, `/compact` summarizes the older turns of the current session and
rewrites its stored history (keeping the recent turns verbatim) so the running
context — and cost — shrinks; `/quit` exits.

## Automatic context compaction

Beyond the manual REPL `/compact`, set `AGENT_AUTO_COMPACT` to a fraction (e.g.
`0.85`) and `runTurn` compacts *before* a turn once the prior turn's input tokens
reached that fraction of the model's context window. Leave it unset to disable.
Because the check lives in `runTurn`, any embedding gets it automatically — not
just the REPL. Override the window with `OPENAI_CONTEXT_WINDOW` if needed.

The fake mode uses a `MockLanguageModelV4` (in `agent.ts`) that streams a canned
`FAKE-OK` reply through the real `streamText` loop — no network, no keys.

## Tests

```bash
npm run typecheck    # tsc --noEmit
npm test             # vitest (fully offline)
```

Covers the adapter event contract (fake path: reasoning → tokens → one usage →
final), `think=false` suppression, session memory, tool_start/tool_end pairing
via an injected tool-calling mock, and pricing.

## Eval

```bash
npx tsx eval/evaluate.ts --fake                # offline plumbing run
npx tsx eval/evaluate.ts                       # real model, needs API config
npx tsx eval/ci_gate.ts --min-score 0.8        # fail on score regression (CI)
```

Dataset lines are `{"query", "eval_type", "criteria": [...]}` with four scorers:
`contains` / `regex` (match stdout), `trajectory` (assert which tools were
called — `criteria: [{"tool", "weight"}]`, optional `"ordered": true`), and
`llm_judge` (a stronger cross-family judge; `EVAL_JUDGE_MODEL`, default
`gpt-4.1`). Each query runs through the CLI with `--trace` to capture the tool
trajectory. `.github/workflows/eval.yml` wires an offline PR gate + opt-in live
gate.

## Tracing (optional)

```bash
npm i @opentelemetry/api @opentelemetry/sdk-trace-node @opentelemetry/exporter-trace-otlp-http
AGENT_TRACING=1 OTEL_EXPORTER_OTLP_ENDPOINT=<collector>/v1/traces npm run dev -- --prompt "..."
```

`tracing.ts` emits OpenTelemetry GenAI spans (agent turn + per-tool) from the
event stream — a no-op unless the OTel packages are installed and tracing is
enabled. Point OTLP at Langfuse / LangSmith / Arize Phoenix / any collector.
Token counts and USD cost show in the REPL status line and the headless usage
line. See `references/observability-guide.md`.

## Deploy

A `Dockerfile` ships for headless/service use:

```bash
docker build -t vercel-ai-agent .
docker run --rm -e OPENAI_API_KEY=sk-... vercel-ai-agent --prompt "hello"
docker run --rm vercel-ai-agent --prompt "hi" --fake    # no key needed
```

Secrets come from env at run time (`.env` is excluded from the image). See
`references/deployment-guide.md`.

## Customization points

- **`src/agent.ts`** — instructions, model wiring, and the `MockLanguageModelV4`
  fake. Add `experimental_output` / `Output.object(...)` for structured output,
  or a `ToolLoopAgent` / handoffs (see `references/vercel-ai-guide.md`).
- **`src/tools.ts`** — replace the demo tools (`wordCount`, `currentDate`) with
  your domain tools: `tool({ description, inputSchema: z.object(...), execute })`.
- **`src/adapter.ts`** — the only file that knows the SDK's `fullStream` part
  types; maps them onto the shared `AgentEvent` contract consumed by every
  interface.
- **`src/main.ts`** — the REPL and headless CLI; swap the REPL for an Ink TUI or
  a FastAPI-style HTTP server without touching the adapter.
- **`eval/dataset.jsonl`** — evaluation cases for your own agent behavior.

## Signing in

Credentials come from `.env` by default. To switch provider or model without
editing it or restarting:

```bash
node dist/main.js --login openai        # prompts for the key (echo off), stores it 0600
node dist/main.js --login               # list what's stored; the active one is marked
node dist/main.js --logout              # stop using it (stays stored — logging back in is free)
node dist/main.js --logout openai       # delete it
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
