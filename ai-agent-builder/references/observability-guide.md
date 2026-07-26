# Observability Guide — Tracing the Agents You Build

Smoke tests prove wiring; evals score behavior; **tracing** shows what actually happened in a run — every tool call, its arguments and result, token usage, cost, and where latency went. Add it for any agent intended for production, and whenever the user asks for tracing, observability, LangSmith/Langfuse/Phoenix, or "why is it slow/expensive."

## What ships in every scaffold

Each `examples/<framework>-agent/` includes `src/<pkg>/tracing.py`: an **env-gated, no-op-by-default** OpenTelemetry layer. It is wired once, around the `run_turn` event stream, in both the TUI worker and the headless CLI — so it needs no per-interface code.

Key design point: `tracing.py` consumes only the generic `AgentEvent` stream (`tool_start`/`tool_end`/`usage`/`final`/`error`), never framework internals. That's why the **same file works identically across every Python scaffold** — the adapter contract is the single integration point. When you swap frameworks you rewrite `adapter.py`; `tracing.py` is untouched. The TypeScript scaffold ports the same design in `tracing.ts` (a `traced()` async generator wrapping the event stream).

It stays a complete no-op unless BOTH hold:
1. `opentelemetry` is installed — `uv pip install '<pkg>[tracing]'` (the `tracing` extra in `pyproject.toml`), and
2. tracing is enabled via env — `AGENT_TRACING=1`, or any `OTEL_EXPORTER_OTLP_ENDPOINT` is set.

Fake runs (`--fake`) are never traced, so offline tests and the eval self-test are unaffected.

## Enabling it

```bash
uv pip install '<pkg>[tracing]'
export AGENT_TRACING=1
export OTEL_EXPORTER_OTLP_ENDPOINT=https://<collector>/v1/traces
export OTEL_EXPORTER_OTLP_HEADERS="Authorization=Bearer <token>"
<pkg>-agent --prompt "..."          # spans export to your backend
```

Vendor routing is entirely via standard OTLP env vars — no code change:

| Backend | `OTEL_EXPORTER_OTLP_ENDPOINT` | Notes |
|---|---|---|
| **Langfuse** | `https://cloud.langfuse.com/api/public/otel` | `OTEL_EXPORTER_OTLP_HEADERS=Authorization=Basic <base64 pk:sk>` |
| **Arize Phoenix** | `http://localhost:6006/v1/traces` (self-host) | OSS; also cloud endpoints |
| **Grafana Tempo / any OTLP collector** | your collector's `/v1/traces` | vendor-neutral |
| **LangSmith** | `https://api.smith.langchain.com/otel/v1/traces` | header `x-api-key: <key>`; LangGraph can also use native LangSmith (below) |

If the collector is unreachable the run still completes — the OTel batch exporter drops spans and logs a transient error rather than failing the turn.

## What gets emitted

Spans follow the OpenTelemetry **GenAI semantic conventions**:

- Parent span `invoke_agent <name>` — attributes `gen_ai.operation.name`, `gen_ai.agent.name`, `gen_ai.conversation.id` (the session id), `gen_ai.request.model`, `gen_ai.input.messages`, `gen_ai.output.messages`, and per-turn `gen_ai.usage.input_tokens` / `output_tokens` / `cached_input_tokens` / `cost_usd` (computed from `pricing.py`).
- Child span `execute_tool <tool>` per tool call — `gen_ai.tool.name`, `gen_ai.tool.call.id`, `.arguments`, `.result`, and OK/ERROR status. Duration is the span's own wall-clock, so tool latency shows directly in the trace.

> The GenAI conventions are still **experimental** — attribute names may shift as they stabilize. If your backend expects a specific schema (e.g. OpenInference), verify against its docs; the mapping lives in one place (`tracing.py`) and is easy to adjust.

## Framework-native alternatives

The shipped layer is vendor-neutral OTLP. Two framework-native options can complement or replace it:

- **LangGraph → LangSmith**: set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY=...` and LangChain auto-instruments the graph (richer LangGraph-specific detail than the generic span layer). Leave `AGENT_TRACING` unset to avoid double-tracing, or run both to compare.
- **Microsoft Agent Framework / OpenAI**: both honor standard `OTEL_*` env and can emit their own model-call spans; the shipped layer adds the agent/tool-level spans on top.

Pick one primary tracer per deploy to keep traces clean. When in doubt, the shipped OTLP layer is the portable default — the same layer across all six Python scaffolds (differing only in `SERVICE_NAME`, the package name, and a comment) and ported to `tracing.ts` in the TypeScript scaffold.

## Cost tracking

Token counts and USD cost render live in the TUI status bar and print on the headless `usage` line; the same figures attach to the parent span. Pricing is one table in `pricing.py` (per-1M input/output rates, with a cached-input discount) and is overridable per gateway via `OPENAI_INPUT_COST_PER_1M` / `OPENAI_OUTPUT_COST_PER_1M`. Unknown models show tokens but no cost rather than guessing.
