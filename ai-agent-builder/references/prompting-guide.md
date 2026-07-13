# Prompting Guide — System Prompts for the Agents You Build

The generated agent's system prompts are load-bearing code. Weak prompts are the #1 cause of broken multi-agent systems: silent mis-routing, agents that never delegate, infinite tool loops. Apply this guide when writing ANY prompt for a built agent; the multi-agent sections are MANDATORY for multi-agent builds.

> **Worked reference:** `examples/langgraph-supervisor-agent/` implements §2 (delegation routing by exact node names), §3 (tool separation — only the researcher owns a tool), §4 (data flow — findings pass researcher→writer), and §5–6 (anti-looping/stop-criteria) end to end, offline-verifiable. Its `prompts.py` is a concrete template for the blocks below.

## 1. One dedicated prompt per agent role

Never write a monolithic "god prompt" or share one generic prompt across roles. Each agent gets its own self-contained prompt covering: its role, its tools, its stop conditions, and (if it delegates) exactly who it delegates to and how. Split by domain:

- **Orchestrator/manager prompt** — planning, decomposition, delegation, synthesis. NOT execution detail.
- **Worker/specialist prompts** — execution and extraction only. Include the concrete task context placeholder the framework provides.

## 2. Delegation routing MUST be explicit (multi-agent, CRITICAL)

The LLM does not inherently know its sub-agents' names. If the prompt says "dispatch a search agent" but never spells out the exact registered name, routing silently fails or defaults to the first/wrong agent. Every delegating agent's prompt MUST contain:

1. The exact list of available delegate names (matching the registered names character-for-character).
2. When to use each one.
3. A concrete example call showing the exact shape.

```markdown
<Delegation Routing>
Available specialists:
- "Searcher" — web research; use for anything requiring external information.
- "Analyzer" — reads and summarizes files already in the workspace.

Example: route to the Searcher with a specific, self-contained task:
  transfer_to("Searcher", task="Find the 2025 revenue of ACME Corp; return sourced figures.")
</Delegation Routing>
```

Per framework, "registered name" means:
- **LangGraph supervisor**: the node names your conditional edge maps route on — the supervisor's prompt must enumerate the exact routing values it may emit.
- **CrewAI hierarchical**: the manager routes on each agent's `role` string — roles must be distinctive and quoted verbatim in task descriptions.
- **Microsoft Agent Framework `as_tool()`**: tool selection is driven by each wrapped agent's `description=` — write descriptions as routing criteria ("A math expert. Use for calculations and symbolic math."), not biography.
- **Pydantic AI agent-as-tool**: a sub-agent is exposed via a delegating `@agent.tool` whose name and docstring drive selection — write the docstring as routing criteria, and pass `usage=ctx.usage` so token counts aggregate across the run.
- **OpenAI Agents SDK handoffs**: the triage agent routes on each handoff target's `name` / `handoff_description` — make those distinctive and write the `handoff_description` as routing criteria. (`agent.as_tool()` uses the tool name/description the same way.)

## 3. Tool separation forces delegation (CRITICAL)

If a parent agent holds the tools its child is supposed to use, the LLM will use them directly and never delegate — bloating its own context and bypassing the architecture. Delegation is enforced **structurally, not by prompts**:

- Give each agent a **selective tool list** — only what its own role needs.
- Withhold child-specific tools from parents (orchestrator gets planning/aggregation tools only; no web search, no file reading if a child owns those).
- Never attach an "everything" tool list to every agent.

## 4. Data-flow propagation between agents (CRITICAL)

When agent A produces an output agent B depends on (a filename, an ID, a URL), A's prompt MUST instruct it to capture that output and embed it verbatim in the delegation instructions. Children cannot read files they were never told about.

```markdown
<Data Flow Rule>
After fetching a page, the tool returns the saved filename. You MUST include that exact
filename in the task you send to the Analyzer:
  transfer_to("Analyzer", task="Read 'acme_2025_report.md' and extract revenue figures.")
</Data Flow Rule>
```

Checklist pass 2 (references/checklist.md §Data flow) verifies this for every parent→child edge.

## 5. Anti-looping (CRITICAL for local/small models)

Small models (<32B) have weak state tracking: after a low-signal successful tool call (a todo write, a note), attention re-weights the same tokens and the model repeats the identical call indefinitely. Inject into every agent prompt when targeting local models (and cheaply worthwhile everywhere):

```markdown
<Anti-Looping>
NEVER call the same tool with the same arguments twice in a row. After a bookkeeping
tool succeeds, you MUST take the next substantive step (delegate, read, write the answer).
If you notice repetition, summarize what you have and stop.
</Anti-Looping>
```

## 6. Stop criteria and proportional effort

Agents default to exhausting their budgets; they also over-plan trivial requests. Include both blocks in orchestrator prompts, the stop block in worker prompts:

```markdown
<Effort Scaling>
Match effort to task complexity. Single-fact question: answer directly, no plan, no
delegation. Multi-source comparison: one delegation per independent angle. Only
open-ended tasks get the full plan → delegate → synthesize cycle.
</Effort Scaling>

<Stop Criteria>
Stop as soon as you have a high-confidence answer from a reliable source — do not use
remaining tool calls just because you have them. If a tool result is unhelpful
(irrelevant, blocked, empty), do not retry the same approach; switch or stop with
what you have.
</Stop Criteria>
```

If you enforce hard tool quotas in code, state the numeric limits in the prompt too — the model can only strategize around budgets it can see.

## 7. Format-string safety (Python runtime traps)

Prompts that pass through `.format()` or f-string interpolation crash or corrupt on literal braces:

- **CrewAI**: `Task.description` and `expected_output` interpolate `{placeholders}` from `kickoff(inputs=...)`. Any literal JSON example inside them needs doubled braces `{{ }}`; an undefined single-brace key raises at kickoff.
- **LangGraph/LangChain**: `ChatPromptTemplate` treats `{x}` as a variable — double braces for literal JSON. Plain-string system prompts (as in `create_react_agent(prompt="...")`) are safe.
- **Microsoft Agent Framework**: `instructions` is a plain string — safe — but any prompt you route through your own `.format()` inherits the trap.

Rule: in any interpolated prompt, literal `{`/`}` are written `{{`/`}}`; verify every remaining single-brace key is actually supplied at runtime.

## 8. Local/small-model addendum

When the target is a local model (llama.cpp, Ollama, LM Studio — see the framework guides' OpenAI-compatible endpoints sections):

- Keep prompts short and imperative; cut narrative backstory to a sentence.
- Include one concrete example per tool the agent must call with structured arguments — small models guess schemas badly.
- Prefer few, well-named tools over many; prune every tool the agent doesn't need (unused tools get hallucinated).
- Chunk reads: never let a tool return unbounded text; cap lines/tokens in the tool itself and say so in the prompt.
- Offload heavy context to sub-agents that return compressed summaries, keeping the orchestrator's window clean.

## 9. Structured output & guardrails (safety layers)

Prompts alone don't enforce a schema or block bad input — pair them with the right structural layer.

**Structured output — native first, validation on top.** When the agent must return typed data (JSON, an enum, a record), rely on the provider's **native structured output**, not prompt begging:

- **LangGraph/LangChain**: `model.with_structured_output(MySchema)` (or a `response_format`).
- **CrewAI**: `Task(..., output_pydantic=MySchema)` → `result.pydantic`.
- **Microsoft Agent Framework**: a `response_format` / typed-output on the client.

Use **Pydantic** (optionally **Instructor**) as a *validation + retry* layer on top — it re-asks on a schema miss — not as the primary mechanism now that native support is reliable. Keep literal `{`/`}` in any schema example doubled if the prompt is interpolated (§7).

**Input/output guardrails — defense in depth.** Guardrails are code around the agent, not lines in the prompt. Place them at two points:

- **Input guardrail** (before the model): prompt-injection / jailbreak / moderation screening — Llama Guard, Prompt Guard, or the provider's moderation endpoint. On a hit: refuse or sanitize before the turn runs.
- **Output guardrail** (after the model, before the user/tools): PII, policy, and format checks — Guardrails AI validators or NeMo Guardrails rails. On a hit: regenerate, redact, or block.

Layer them (fast classifier + policy check + structured-output enforcement) rather than trusting one. This is the same principle as the destructive-tool rule: **enforce safety structurally** (a validator, an approval gate, a selective tool list), never by asking the model nicely in the prompt. Gate destructive or irreversible tools behind human approval regardless of guardrails (checklist.md §3).
