# Deployment Guide — Shipping the Agents You Build

The scaffolds build and verify an agent; this guide gets it running somewhere other than your terminal. Read it when the user asks to deploy, containerize, host, or serve the agent. The delivered project already has everything you need: a headless entry (`--prompt`), the `run_turn` adapter, and (optionally) the FastAPI service from interface-guide.md § API.

## What to run in production

The **TUI is for humans at a terminal — never containerize it.** Two production shapes:

- **One-shot / batch** — `<pkg>-agent --prompt "..."` per invocation (cron, queue worker, CI step). The shipped Dockerfile targets this by default.
- **Long-running service** — the FastAPI app (interface-guide.md § API) behind `uvicorn`, one HTTP endpoint per turn with SSE streaming. Add `fastapi`/`uvicorn` and a `main:app`, then override the container command (below).

Both consume the same `run_turn` adapter, so nothing about the agent core changes between them.

## Container

Every scaffold ships a `Dockerfile` (+ `.dockerignore`). It installs the package into a slim image, runs as a non-root user, and bakes **no secrets** — config comes from env at run time:

```bash
docker build -t my-agent .

# one-shot headless
docker run --rm -e OPENAI_API_KEY=sk-... my-agent --prompt "hello"

# with tracing enabled (needs the [tracing] extra — see the Dockerfile comment)
docker run --rm -e OPENAI_API_KEY=sk-... \
  -e AGENT_TRACING=1 -e OTEL_EXPORTER_OTLP_ENDPOINT=https://collector/v1/traces \
  my-agent --prompt "hello"

# as an HTTP service (after adding fastapi+uvicorn and main:app):
docker run --rm -p 8000:8000 -e OPENAI_API_KEY=sk-... \
  --entrypoint uvicorn my-agent <pkg>.main:app --host 0.0.0.0 --port 8000
```

Point at a local/hosted OpenAI-compatible endpoint the same way as everywhere else — `-e OPENAI_API_BASE=... -e OPENAI_MODEL=...` (key defaults to `"dummy"` when a base URL is set).

## Secrets & config

- **Never bake secrets into the image.** `.dockerignore` excludes `.env`; pass keys via `-e`, an orchestrator secret, or a mounted file — not `COPY .env`.
- Ship only `.env.example`. The env contract is the whole config surface: `OPENAI_API_KEY`, `OPENAI_API_BASE`, `OPENAI_MODEL`, optional pricing/tracing/memory vars.
- For a fleet, put an **LLM gateway** in front (LiteLLM, Portkey, Cloudflare AI Gateway) and set `OPENAI_API_BASE` to it — you get routing, per-key budgets, caching, and centralized cost/observability without touching agent code. This reuses the existing OpenAI-compatible contract exactly.

## Scaling & state

Session memory is **in-process** by default, so a second replica won't see the first's conversations. To scale horizontally, either:

- pin a conversation to a replica (**sticky sessions** by `session_id`), or
- move state to a shared store — a persistent checkpointer (LangGraph `PostgresSaver`/`SqliteSaver`), an external session store (Microsoft Agent Framework), or a long-term memory layer (memory-guide.md).

Add a health check (`GET /` on the API, or a `--prompt "ping" --fake` liveness probe), set sane per-turn timeouts, and cap concurrency to your model provider's rate limits.

## Managed agent runtimes (when you don't want to run containers)

If the user is already in a cloud, a managed runtime removes the ops burden — deploy the same framework code:

- **AWS Bedrock AgentCore** — bring-your-own-framework (LangGraph/CrewAI/custom); composable Runtime/Memory/Identity/Gateway/Observability.
- **Google Vertex AI Agent Engine** — first-class target for agents; pairs with A2A.
- **LangGraph Platform** — managed deploy for LangGraph graphs (persistence, HITL, scheduling built in).
- **Cloudflare Agents** — each agent as a Durable Object; good for many long-lived, cheaply-idle sessions.

Match the runtime to the framework and the user's existing cloud; otherwise the portable container above runs anywhere.

## Verification before handing off

- `docker build` succeeds and `docker run ... --prompt "hi" --fake` prints the deterministic answer, exit 0 (proves the image without needing keys).
- One real turn against the configured model/endpoint.
- No secret is present in the image (`docker history`/a layer scan shows no `.env`, no baked key).
- If serving: the API returns a streamed response and a health check passes.
