# Build Checklist — Two Mandatory Passes

Run this checklist **twice** per build. Failing to run it produces the classic silent failures: mis-routed delegation, agents that never delegate, prompts referencing tools that were never attached.

- **Pass 1 — after planning, before writing code**: structural correctness (§1–§3).
- **Pass 2 — after writing code, before yielding**: data-flow and runtime integrity (§4–§6).

State explicitly in your final report that both passes were performed and what, if anything, they caught.

## Pass 1 — Structural (plan review)

### 1. Framework & topology
- [ ] Framework choice follows SKILL.md Phase 2 rules, and the one-line rationale was stated to the user.
- [ ] Topology is the **minimum** that satisfies the ask — no multi-agent system for a single-agent task, no orchestrator for a linear pipeline.
- [ ] Interface matches Phase 3 (TUI vs CLI vs API vs library), and a headless entry (`--prompt`) is planned regardless of interface.
- [ ] Model target identified: cloud OpenAI, hosted OpenAI-compatible proxy, or local server → `OPENAI_API_BASE`/`OPENAI_MODEL`/`OPENAI_API_KEY` env contract planned per the framework guide's OpenAI-compatible endpoints section.

### 2. Scaffold integrity
- [ ] Started by **copying** the matching `examples/<framework>-agent/` scaffold — not regenerating a project from snippets.
- [ ] Planned edits concentrate on the customization surface: agent/crew/graph definition module, `tools.py`, prompts, `pyproject.toml` (name + script), `README.md`, `.env.example`. The `events.py`/`adapter.py` contract, `tui.py` engine, and the shared `pricing.py`/`tracing.py` stay untouched unless the requirement genuinely demands it.
- [ ] Project renamed: `pyproject.toml` `name` + `[project.scripts]` entry reflect the agent being built.
- [ ] Unused scaffold tools are planned for **deletion** (unused tools waste context and get hallucinated).

### 3. Tools & security
- [ ] Each agent has a **selective** tool list; parents do NOT hold their children's tools (tool separation forces delegation — prompting-guide.md §3).
- [ ] No shell/code-execution tool unless the user explicitly requested it. If requested: sandboxed (E2B/Modal for CrewAI; a hosted/sandboxed executor for Microsoft Agent Framework) or gated behind human approval.
- [ ] MCP tools (if used) wired per the framework guide's **MCP servers** section (LangGraph `langchain-mcp-adapters`; CrewAI `MCPServerAdapter`; Agent Framework `MCPStdioTool`/HTTP/Websocket); each agent gets only the servers its role needs; destructive MCP tools gated behind approval.
- [ ] Destructive tools (file deletion, writes outside workspace, network mutation) are gated behind human-in-the-loop approval or omitted.
- [ ] Secrets live in env vars with a shipped `.env.example`; nothing hardcoded.
- [ ] Structured output (if the agent returns typed data) uses the framework's native mechanism with Pydantic validation on top, not prompt-only formatting; any input/output guardrail is a code layer, not a prompt instruction (prompting-guide.md §9).
- [ ] Long-term memory (if requested) is opt-in via `MEMORY_BACKEND` (session-only default stays hermetic), scoped by user/session, and never stores secrets (memory-guide.md).
- [ ] Structured store (if the agent persists queryable records) uses an env-overridable on-disk DB, an idempotent upsert keyed by a natural id (re-ingest doesn't duplicate), read-back tools, and — if ingesting local files — a deterministic no-model `/import` path; not shipped by default (structured-store-guide.md).

## Pass 2 — Data-flow & runtime (code review)

### 4. Name and wiring alignment
- [ ] Every delegation target name in a prompt matches a registered name **character-for-character** (LangGraph routing values ↔ node names; CrewAI role strings; Microsoft Agent Framework tool/agent names and descriptions; Pydantic AI delegating-tool names/docstrings; OpenAI Agents SDK handoff `name`/`handoff_description`; Vercel AI SDK tool names/descriptions).
- [ ] Every tool referenced in any prompt is actually imported and attached to that agent's tool list (a described-but-unattached tool = agent "thinks about" the action and never performs it).
- [ ] Every delegating agent's prompt enumerates its delegates and includes one concrete example call (prompting-guide.md §2).
- [ ] Framework-specific wiring: CrewAI task `context=[...]` chains match the intended data flow; LangGraph conditional-edge maps cover every routing value the prompt allows (including the terminal one); Microsoft Agent Framework `as_tool()` agents have routing-quality `description=`; Pydantic AI delegating tools pass `usage=ctx.usage` and (if used) `output_type=` validates the returned shape; OpenAI Agents SDK handoffs are listed in `handoffs=[...]` with distinctive `handoff_description`.

- [ ] Credential display agrees with the client: every status surface (TUI header, `/config`, CLI banner) takes its endpoint from `auth.display_endpoint()` / `displayEndpoint()` — never a direct `OPENAI_API_BASE` read, a hardcoded `https://api.openai.com/v1`, or a `resolve()` call (which expands the key on a render path) — and `/login`, `/logout` and the model picker each repaint the header. A wrong endpoint in the header has no failing request behind it, so only an equivalence test catches it (auth-login-guide.md → Surfaces).

### 5. Data flow between agents
- [ ] For every parent→child edge: the parent's prompt instructs it to capture its own tool outputs (filenames, IDs, URLs) and embed them verbatim in the delegation instructions.
- [ ] No literal `{`/`}` in interpolated prompt strings without doubling (prompting-guide.md §7); every remaining single-brace placeholder is supplied at runtime.
- [ ] Anti-looping and stop-criteria blocks present (mandatory for local models; recommended always).

### 6. Runtime verification
- [ ] Offline smoke tests pass with no API keys (`pytest tests/ -q`).
- [ ] Headless fake run works: `python -m <pkg>.main --prompt "hi" --fake` → deterministic final answer, exit 0.
- [ ] If keys/endpoint available: one real end-to-end turn exercised.
- [ ] TUI (if delivered): one message round-trip verified (Textual pilot test or `--prompt` equivalence).
- [ ] **State transitions covered** (`tests/test_transitions.py`): a turn after a model switch, a
      thinking toggle, a reset, a compaction, and a cancelled turn; sessions stay isolated; odd
      prompts still end in exactly one terminal event. Single-turn tests pass straight through this
      whole class of bug — every defect found reviewing these scaffolds lived in a transition, not
      in a turn. Keep the matrix when you copy a scaffold, and extend it with any new state your
      agent adds. Note it asserts liveness; assert continuity separately where history must survive.
- [ ] **An interrupted turn cannot brick the session.** If the framework appends to its stored
      history AS the run proceeds (LangGraph checkpointers, Agent Framework `AgentSession`), a
      cancel or a mid-tool failure strands a tool call with no result — a shape every provider
      rejects, so every LATER turn then fails before it starts and only clearing the session
      escapes. Those scaffolds run `repair_tool_call_pairs` before each turn and report what they
      repaired. Frameworks that commit history only from a COMPLETED run (OpenAI Agents, Pydantic
      AI, Vercel AI) are immune by construction — check which kind you have rather than assuming,
      and test it by stranding a call in the history and taking another turn.
- [ ] Eval harness (if requested): `eval/dataset.jsonl` is agent-specific, not the scaffold placeholder; the right scorers are used (trajectory for tool-path correctness, llm_judge for synthesis); CI floor set from a baseline if gating (evaluation-guide.md).
- [ ] Observability (if tracing requested): `[tracing]` extra installed, `AGENT_TRACING`/`OTEL_EXPORTER_OTLP_*` documented, one primary tracer chosen (observability-guide.md).
- [ ] Deployment (if requested): image builds, `docker run ... --prompt "hi" --fake` exits 0, no secret baked into the image, TUI not containerized; horizontal scaling has sticky sessions or a shared store (deployment-guide.md).
- [ ] `README.md` rewritten for this agent: actual run commands, actual tools, cloud + local config.
