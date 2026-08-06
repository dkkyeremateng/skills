---
name: ai-agent-builder
description: Builds specialized AI agents and multi-agent systems in Python (LangGraph, CrewAI, Microsoft Agent Framework, Pydantic AI, or the OpenAI Agents SDK) or TypeScript (the Vercel AI SDK). Automatically selects the framework from the user's agent description and required functionality, then scaffolds, implements, and delivers the agent with either a TUI (Textual/Rich terminal app) or a non-TUI interface (CLI, HTTP API, streaming REPL, or importable library). Use when the user asks to create, build, scaffold, or generate an AI agent, agent team, crew, agentic workflow, or terminal-based agent app.
---

# AI Agent Builder

Build production-quality AI agents on one of five **Python** frameworks — **LangGraph**, **CrewAI**, **Microsoft Agent Framework**, **Pydantic AI**, or the **OpenAI Agents SDK** — or on the **Vercel AI SDK** (**TypeScript** track), choosing the framework from the user's description, and deliver it as a TUI or non-TUI application.

## Workflow

Follow these phases in order. Do not skip phase 1 or 2 — the framework and interface decisions drive everything downstream.

**Path resolution:** all `references/...` and `examples/...` paths below are relative to the directory containing this SKILL.md (which may be loaded from a global or project skills directory) — resolve against SKILL.md's location, not the cwd.

**Read budget:** read only what the build needs. Always: the matching framework guide + `references/interface-guide.md`. Multi-agent builds: `references/prompting-guide.md` (mandatory), and for a **worked multi-agent reference** see `examples/langgraph-supervisor-agent/` (a supervisor routing to researcher + writer specialists — demonstrates delegation routing, tool separation, data flow, and anti-looping prompts, fully offline-verifiable). Conditionally: `references/evaluation-guide.md` (only if evaluation/eval/CI requested), `references/observability-guide.md` (only if tracing/observability/LangSmith/Langfuse/Phoenix requested), `references/memory-guide.md` (only if cross-session/long-term/persistent memory requested — both session memory and an opt-in long-term `memory.py`/`memory.ts` module already ship), `references/structured-store-guide.md` (only if the agent must persist *structured, queryable* records — import/ingest a file, extract entities into a filterable table, build a catalog, idempotent re-import — as opposed to fuzzy recall), `references/auth-login-guide.md` (the credential store + `/login` SHIPS in every scaffold — read this only when changing how credentials resolve, or when a provider needs the non-shipped OAuth flow), `references/deployment-guide.md` (only if deploy/containerize/host/serve requested), the framework guide's OpenAI-compatible endpoints section (only if targeting local/self-hosted models or a hosted proxy). `references/checklist.md` is always applied (Phase 5).

### Phase 1 — Extract requirements

From the user's prompt, extract and record:

1. **Agent topology** — single agent, fixed pipeline of agents, role-based team, or custom graph of steps?
2. **Control flow** — linear, branching/conditional, loops, human approval gates, long-running/resumable?
3. **Tools** — web search, code execution, file I/O, MCP servers, custom APIs?
4. **Memory/state** — stateless one-shot, per-session conversation, or persistent cross-session memory?
5. **Interface** — TUI (interactive terminal app), CLI (one-shot command), HTTP API, or library?
6. **Deployment context** — prototype vs production, ecosystem constraints (LangChain, Microsoft/.NET)?
7. **Model target** — cloud OpenAI (default), or any OpenAI-compatible endpoint: hosted proxies (OpenRouter, Together, Groq, vLLM serve) or local servers ("local", "Ollama", "llama.cpp", "LM Studio", "offline") → use the framework guide's OpenAI-compatible endpoints section; for small local models also prompting-guide.md §8.
8. **Credentials** — every scaffold ships a credential store + `/login` that outranks `OPENAI_*`; nothing to decide unless the user names a provider that issues no API key (browser-only OAuth), which is the one part `references/auth-login-guide.md` does NOT ship.

If the prompt is silent on interface, default to **non-TUI CLI** for one-shot tasks and **TUI chat** for conversational agents. Only ask the user when requirements genuinely conflict.

### Phase 2 — Select the framework

Apply the first matching rule:

| # | Signal in user's description | Framework |
|---|---|---|
| 1 | Explicit framework request | Use it (honor the user) |
| 2 | TypeScript/JavaScript/Node, Next.js or Vercel ecosystem, a web-app backend, or an explicit "TS/JS agent" | **Vercel AI SDK** (TypeScript track) |
| 3 | Microsoft/.NET-aligned production agent, Semantic Kernel, "Microsoft Agent Framework"/"MAF", or migrating from AutoGen or Semantic Kernel to a supported successor | **Microsoft Agent Framework** |
| 4 | Role-based team ("researcher + writer + reviewer"), task pipeline, crew, fast time-to-value, built-in memory/knowledge sources, hierarchical manager | **CrewAI** |
| 5 | Structured/validated output is central, type-safety or testability is a priority, a Pydantic- or FastAPI-heavy codebase, or a straightforward single tool-using agent | **Pydantic AI** |
| 6 | OpenAI-centric agent, explicit "OpenAI Agents SDK"/"Swarm", handoff-style multi-agent delegation, or built-in input/output guardrails as a priority | **OpenAI Agents SDK** |
| 7 | Custom control flow (state machine, branching, loops), durable/long-running execution, checkpoint & resume, human-in-the-loop gates, time-travel debugging, LangChain ecosystem, single sophisticated agent that will grow | **LangGraph** |
| 8 | Ambiguous multi-agent | **CrewAI** (highest-level, fastest to working system) |
| 9 | Ambiguous single agent | **Pydantic AI** if the output is typed/validated and no custom control flow is needed; otherwise **LangGraph** (`create_agent` prebuilt; room to grow into custom graphs) |

Tie-breakers:
- **Language is a hard constraint**: TypeScript/JavaScript/Node → **Vercel AI SDK**; everything else → a Python framework. Rules 3–9 apply only within the Python track.
- Both CrewAI and LangGraph fit → **production durability/control wins → LangGraph**; **prototype speed wins → CrewAI**.
- Pydantic AI vs LangGraph (single agent) → **typed/validated output + simplicity + testability wins → Pydantic AI**; **custom control flow, durable/resumable execution, or HITL gates win → LangGraph**.
- Pydantic AI vs OpenAI Agents SDK (single agent) → **typed/validated output + type-safety wins → Pydantic AI**; **OpenAI-native, handoff multi-agent, or guardrail-first wins → OpenAI Agents SDK**.
- Microsoft/.NET stack or cross-language (.NET + Python) requirement → **Microsoft Agent Framework**.
- AutoGen is no longer offered — it is in maintenance mode and superseded by **Microsoft Agent Framework**; route any "AutoGen" or "migrating from AutoGen" request there.

**Always state the chosen framework and a one-line rationale to the user before building.**

### Phase 3 — Select the interface

| Signal | Interface | Guide |
|---|---|---|
| "terminal UI", "TUI", "interactive terminal chat", "dashboard in terminal" | Textual TUI | `references/interface-guide.md` § Textual |
| "show streaming output nicely", simple interactive REPL | Rich console loop | `references/interface-guide.md` § Rich |
| "command", "script", "run and exit", batch/one-shot | CLI (typer/argparse) | `references/interface-guide.md` § CLI |
| "API", "service", "endpoint", "webhook" | FastAPI service | `references/interface-guide.md` § API |
| "package", "importable", "SDK" | Library module | `references/interface-guide.md` § Library |

The interface table above is the Python track. The **TypeScript track** (Vercel AI SDK) ships a streaming **REPL** + headless CLI by default (no Textual TUI); swap the REPL for Ink or an HTTP server if the user needs a richer UI. Both tracks keep the headless `--prompt`/`--fake` contract.

### Phase 4 — Scaffold and implement

1. Read the matching framework guide **before writing code**: `references/langgraph-guide.md`, `references/crewai-guide.md`, `references/agent-framework-guide.md`, `references/pydantic-ai-guide.md`, `references/openai-agents-guide.md`, or `references/vercel-ai-guide.md` (TypeScript) — plus `references/interface-guide.md` for the chosen interface and its streaming adapter. Multi-agent: also `references/prompting-guide.md`. Tracing/observability requested: also `references/observability-guide.md`. Each framework guide has an **MCP servers** section — read it when the agent integrates MCP tools.
2. **Copy the matching scaffold — never regenerate from scratch.** `examples/langgraph-agent/`, `examples/crewai-agent/`, `examples/agent-framework-agent/`, `examples/pydantic-ai-agent/`, or `examples/openai-agents-agent/` (Python) — or `examples/vercel-ai-agent/` (TypeScript) — is a complete, tested project (adapter + streaming interface + headless CLI + offline smoke tests + eval harness + Dockerfile). The Python scaffolds ship a Textual TUI; the TypeScript scaffold ships a streaming REPL instead. Copy it to the target directory — **source tree only**: for Python exclude `.venv/`, `.pytest_cache/`, `__pycache__/`, `*.pyc`, `.DS_Store`, and any local `.env`; for TypeScript exclude `node_modules/`, `dist/`, and `.env`. Prefer `rsync -a --exclude .venv --exclude node_modules --exclude dist --exclude __pycache__ --exclude .pytest_cache --exclude '*.pyc' --exclude .env --exclude .DS_Store examples/<framework>-agent/ <target>/` over a bare `cp -r`. (TypeScript uses `npm install` / `tsx` / `vitest`, not `uv`/`pytest`; the AgentEvent fields are camelCase.) Then make **light modifications**:
   - Customization surface: the agent/graph/crew definition module, `tools.py`, prompts, `pyproject.toml` (rename project + `[project.scripts]`), `README.md`, `.env.example`, `eval/dataset.jsonl`.
   - Keep untouched unless the requirement demands it: `events.py`, `adapter.py`'s contract, `tui.py`, `eval/evaluate.py`.
   - **Prune** scaffold tools and demo code the agent doesn't need — unused tools waste context and get hallucinated.
   - Interface differs from TUI (API/library)? Keep the adapter and headless CLI, add the interface layer from interface-guide.md.
3. Run checklist **pass 1** (`references/checklist.md` §1–3) against your plan before writing code.
4. Implement in this order: agent core → tools → prompts (prompting-guide.md) → memory/state → interface wiring. Cross-session memory requested: `references/memory-guide.md` (keep it opt-in via `MEMORY_BACKEND`; session memory ships by default). Persist/query *structured* records (import a file, extract entities into a filterable table, idempotent re-import): `references/structured-store-guide.md` (add a `store.py` + ingest/query tools + optional `/import` command; not shipped by default — add only when asked). Credentials: `auth.py`/`auth.ts` + `/login`/`--login` already ship — leave them wired unless the user asks for browser-flow OAuth, which `references/auth-login-guide.md` covers. Structured output or safety screening requested: prompting-guide.md §9. Deployment/containerization requested: `references/deployment-guide.md` (a `Dockerfile` ships in each scaffold).
5. Keep secrets in env vars (`OPENAI_API_KEY`, etc.); never hardcode. Ship a `.env.example`.

### Phase 5 — Verify

- Run checklist **pass 2** (`references/checklist.md` §4–6) against the code — name alignment, data-flow, format-string traps.
- Offline proof (no API keys): `pytest tests/ -q` passes AND `python -m <pkg>.main --prompt "hi" --fake` prints a deterministic answer, exit 0.
- The scaffolds ship a **state-transition matrix** (`tests/test_transitions.py`): turns across a model switch, thinking toggle, reset, compaction and cancellation, plus session isolation and odd prompts. Keep it and extend it for any state the agent adds — single-turn tests do not catch transition bugs, which is where every defect found in these scaffolds has lived.
- **A stored history must never hold a tool call with no result.** Every provider rejects that shape, so ONE interrupted turn makes every LATER turn fail on the way in — the session answers nothing until it is cleared, which throws away the conversation to fix a bookkeeping artifact. Which side of this a framework lands on is decided by *when* history is committed: written only from a completed run (OpenAI Agents, Pydantic AI, Vercel AI) it cannot happen; appended to as the run proceeds (LangGraph checkpointers, Agent Framework `AgentSession`) it happens on any cancel or mid-tool failure. Those scaffolds carry a `repair_tool_call_pairs` + `heal_*` pass that runs before each turn: synthesize an error result for an unanswered call, drop a result whose call is gone, and announce the repair rather than editing the conversation silently. Say the result is missing, never that the tool failed — the call may have succeeded with only its result lost.
- If keys or a local endpoint are available, run one real end-to-end turn.
- For TUIs: one message round-trip via the Textual pilot test or the app's `--once` flag.
- If evaluation was requested: agent-specific `eval/dataset.jsonl` + a harness run (`references/evaluation-guide.md`).
- Report to the user: framework chosen + why, project layout, how to run (cloud AND local config), what was verified, and that both checklist passes were performed.

## Framework cheat sheet

Python frameworks:

| | LangGraph | CrewAI | Microsoft Agent Framework | Pydantic AI | OpenAI Agents SDK |
|---|---|---|---|---|---|
| Abstraction | Low-level graph runtime | High-level role-based | Agents + graph workflows | Type-safe agent + validation | Lightweight agent SDK |
| Agent unit | Graph node / prebuilt ReAct agent | `Agent(role, goal, backstory)` | `Agent(client, instructions, tools)` | `Agent(model, output_type, tools)` | `Agent(name, instructions, tools)` |
| Multi-agent | Subgraphs, supervisor | `Crew` (sequential/hierarchical), `Flow` | `Agent.as_tool()`, `WorkflowBuilder` | Agent-as-tool delegation | Handoffs, `as_tool()` |
| State | `StateGraph` schema + checkpointers | `crew memory`, `Flow.state` | `AgentSession` / workflow state | `message_history` list | input list / Sessions |
| Human-in-loop | `interrupt()` built-in | `human_input=True` on tasks | Approval-mode tools / workflow gates | Tool approval / Temporal | `needs_approval` tools |
| Streaming | `astream(stream_mode=...)` | Event bus / callbacks | `run(stream=True)` (Content deltas) | `run_stream_events()` (typed events) | `run_streamed()` (typed events) |
| Tracing | shipped OTel layer + native LangSmith | shipped OTel layer | shipped OTel layer + native `OTEL_*` | shipped OTel layer + native Logfire | shipped OTel layer (SDK tracing off) |
| Status (2026) | Active (v1.x) | Active (v1.15+) | Active (v1.x) | Active (v1.x) | Active (pre-1.0) |

TypeScript track — **Vercel AI SDK** (`ai` 7.x): agent = `streamText({ model, tools })` (+ `ToolLoopAgent`); multi-agent = agent-as-tool / handoffs; state = `ModelMessage[]`; streaming = `fullStream` typed parts; tools = `tool({ inputSchema: z.object(...) })`; structured output = `generateObject` / `Output.object`; tracing = ported OTel layer; interface = streaming REPL (not Textual). Active (v7).

## Hard rules

- MUST state framework choice + rationale before implementing.
- MUST copy the matching `examples/<framework>-agent/` scaffold as the starting point; regenerating the project from scratch is PROHIBITED.
- MUST run `references/checklist.md` twice: pass 1 after planning, pass 2 after coding.
- MUST pin the framework major version in `pyproject.toml` (or `package.json` for the TypeScript track).
- MUST keep the offline smoke tests and the `--prompt`/`--fake` headless contract working in the delivered project.
- MUST honor the OpenAI-compatible env contract in every delivered agent: `OPENAI_MODEL`, `OPENAI_API_KEY`, and optional `OPENAI_API_BASE` pointing at any OpenAI-compatible server (hosted proxy or local), with the key defaulting to `"dummy"` when a base URL is set. The scaffolds implement this; do not remove it. If a credential store is added (`references/auth-login-guide.md`), it goes IN FRONT of that contract, never in place of it — resolution is explicit argument → store → env — and a stored credential must supply its endpoint and key as a PAIR, never half from the store and half from the environment. Enforce the pair with a placeholder, not `None`: a key that expands to nothing (unset `$VAR`, blocked `!cmd`) is a *broken* credential, and every client library — langchain, the OpenAI SDK, the Vercel AI SDK — reads `OPENAI_API_KEY` itself when handed a `None`/absent key, silently rebuilding the mismatch. `auth.PLACEHOLDER_KEY` + `auth.key_unresolved()` (surfaced in `/config`) is the shipped answer.
- MUST keep the shipped observability layer intact: every scaffold has an env-gated `tracing.py` (`tracing.ts` in TypeScript) that emits OpenTelemetry GenAI spans from the event stream (no-op unless `AGENT_TRACING=1`/`OTEL_EXPORTER_OTLP_*` set and the tracing deps installed), plus token/cost tracking in the interface and headless output. Do not delete it; see `references/observability-guide.md` when tracing is requested.
- MUST preserve the eval harness's four scorers (contains/regex/trajectory/llm_judge), the headless `--trace FILE` flag they depend on, and the CI gate (`eval/ci_gate.py`, `eval/ci_gate.ts` in TypeScript); see `references/evaluation-guide.md` when eval or CI gating is requested.
- MUST keep the opt-in long-term memory module (`memory.py`/`memory.ts`, `MEMORY_BACKEND`-gated, no-op by default) and its `run_turn` wiring (recall→inject→remember); it's off unless requested. See `references/memory-guide.md` when cross-session memory is asked for.
- MUST keep the shipped credential store (`auth.py`/`auth.ts`) and its `/login` + `--login` surfaces, including the autouse `_isolated_auth_store` fixture in `tests/conftest.py` — without that fixture the suite reads the developer's real store and a failing assertion prints a live API key into CI output. Every model constructor resolves through `auth.resolve(...)`; do not reintroduce a direct `os.environ.get("OPENAI_API_KEY")` read at a model seam. Keep `auth.redact()` **called** at every user-visible seam (`_line` and `mark_error` in the TUI, the headless stderr/stdout error prints) — provider SDKs echo the key back on some failures, so an unwired `redact` puts a live credential on screen, into `/export`, and into CI logs. Every surface that *displays* the endpoint or model resolves it through `auth.display_endpoint()` / `auth.display_model()` (`displayEndpoint`/`displayModel` in TypeScript): a direct `OPENAI_API_BASE` read in a header prints `api.openai.com` while the turn goes to the stored credential's gateway, and a `resolve()` call on a render path expands the key — a subprocess per repaint for a `!command` helper. See `references/auth-login-guide.md`.
- MUST apply the **Console refinements** in `references/interface-guide.md` when delivering a Textual TUI (copying a scaffold's `tui.py` already includes them): flat transcript layout, chronological ordering (reset the answer bubble on `tool_start`/`reasoning`), persistent working spinner, `abort()` of orphaned tool panels on error/cancel, the `think` scratchpad tool → 💭 reasoning with a duration, thinking panels styled like tool panels, live per-call token usage, `/thinking on|off`, `OPENAI_CONTEXT_WINDOW`, `format_duration` (durations roll to `1m 05s` past 60s), `/compact` (summarize older turns → rewrite the session's stored history so `ctx%` drops; per-framework state store, fake-mode stub, `_reset_tokens()` also fixes `/new`; omit only where the framework is stateless per turn, like CrewAI) — and its interface-agnostic twin `AGENT_AUTO_COMPACT` (a context-window fraction that makes `run_turn` auto-compact before a turn, so headless/eval/service callers get it too, not just the TUI command), terminal-native selection/copy with an `F2` mouse-release toggle (no in-app `ALLOW_SELECT`), the `on_descendant_blur` guard that keeps the prompt focused, and quit on `Ctrl+Q` (never bind `Ctrl+C` to quit — leave Textual's `help_quit` warning active so a reflexive Ctrl+C doesn't exit). Do not regress them.
- NEVER include a shell/code-execution tool unless the user explicitly requested it; if requested, sandbox it (E2B/Modal for CrewAI; a hosted/sandboxed executor for Microsoft Agent Framework) or gate it behind human approval.
- MUST gate destructive tools (deletes, out-of-workspace writes) behind human-in-the-loop approval or omit them; prune every unused scaffold tool.
- NEVER mix frameworks in one agent unless the user explicitly asks.
- NEVER block the TUI event loop with synchronous agent calls — use the adapter patterns in the interface guide.
