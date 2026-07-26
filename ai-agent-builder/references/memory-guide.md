# Memory Guide — Session vs Long-Term Memory

Two different things get called "memory." The first is always on; the second ships wired-up but disabled — enable it only when the agent must remember across separate conversations.

- **Short-term / session memory** — the running conversation: prior turns in *this* session. Already shipped in every scaffold (LangGraph `MemorySaver` keyed by `thread_id`; CrewAI is single-kickoff; Microsoft Agent Framework `AgentSession`; Pydantic AI and the OpenAI Agents SDK carry a per-session message/input list). The adapter threads it through automatically. Nothing to add for "remembers earlier in the chat."
- **Long-term / semantic memory** — facts that persist *across* sessions and are retrieved on demand: user preferences, accumulated knowledge, past outcomes. The module ships in every scaffold (`memory.py` / `memory.ts`) but is **off unless `MEMORY_BACKEND` is set**, so nothing persists by default. Turn it on when the user says "remembers me next time," "learns over time," "personalized," or the agent accumulates knowledge a single session can't hold — and see the write-policy cautions below before pointing it at production.

Read this guide when long-term memory is requested. Default to **session-only** otherwise — long-term memory is a real dependency (a store, embeddings, a write policy) and a privacy surface; don't add it speculatively.

> A **third** thing also gets called memory: *exact, queryable records* the agent ingests or produces (imported rows, extracted entities, a catalog you filter by field). That's a **structured store**, not fuzzy recall — see `references/structured-store-guide.md`. Rule of thumb: recall "things like X" → this guide; filter/aggregate exact records by field → structured store.

## Decision: native layer vs external layer

| | Framework-native | External layer (mem0 / Zep / Letta) |
|---|---|---|
| Best when | Staying in one framework; simple key/value or namespaced recall | Cross-framework portability; semantic/graph recall; managed dedup + invalidation |
| Cost | No new service | A dependency (and often a hosted account) |
| Portability | Rewritten if you swap frameworks | Survives a framework swap (it's just a tool/step) |

Prefer **native** for simple per-user recall; prefer an **external layer** when memory quality matters (contradiction handling, semantic search) or when you want it independent of the framework.

## Framework-native long-term memory

**LangGraph — Store / LangMem.** A `BaseStore` gives namespaced, cross-thread memory that outlives any single `thread_id`:

```python
# uv pip install langgraph  (SqliteStore/PostgresStore for persistence; langmem for extraction)
from langgraph.store.memory import InMemoryStore
store = InMemoryStore(index={"dims": 1536, "embed": "openai:text-embedding-3-small"})
# in a node: namespace by user so recall is scoped to them
store.put(("memories", user_id), key="pref-1", value={"text": "prefers metric units"})
hits = store.search(("memories", user_id), query="units", limit=3)
graph = builder.compile(checkpointer=checkpointer, store=store)  # store injected into nodes
```

Swap `InMemoryStore` for a Postgres/Sqlite store to persist. `langmem` adds automatic fact extraction/consolidation on top.

**CrewAI — built-in memory.** `Crew(memory=True)` enables short-term (RAG), long-term (SQLite across kickoffs), and entity memory; `user_memory` / an external provider handles per-user recall. It triggers embedding calls, so it needs an embedder — **disable it offline / for local models unless a local embedding endpoint is configured** (see crewai-guide.md OpenAI-compatible section).

**Microsoft Agent Framework — beyond the session.** `AgentSession` is per-conversation. For cross-session memory, back the agent with a persistent history/context provider or inject retrieved memories into `instructions`/context before `run` — typically via an external layer below.

**Pydantic AI — message history + external layer.** The session is a `message_history` list; there's no built-in long-term store, so cross-session memory comes from an external layer (below) surfaced as a tool or a retrieval step that prepends memories to the run — a natural fit for its dependency-injection (`deps`) model.

## External layers (framework-agnostic)

These plug in two ways: as **tools** the agent calls (`search_memory`, `add_memory`), or as a **retrieval step** that injects relevant memories into the prompt before the turn. Both are portable across every framework scaffold (mem0 and Zep ship JS SDKs too, so they apply to the TypeScript track as well).

- **mem0** — universal memory layer; single-pass fact extraction, token-efficient. Good default for "remember user facts." Self-host or hosted.
- **Zep / Graphiti** — bi-temporal knowledge graph with automatic fact invalidation (a new contradicting fact closes the old one's validity window). Best when facts change over time and stale recall is dangerous.
- **Letta (MemGPT)** — agent self-manages a memory hierarchy via tool calls; heavier, for agents whose memory management is itself the point.

```python
# Example: mem0 as a retrieval step in the adapter, before run_turn's model call
from mem0 import Memory
mem = Memory()
hits = mem.search(query=user_msg, user_id=session_id, limit=5)
context = "\n".join(h["memory"] for h in hits)      # prepend to instructions/system
# ...after the turn, persist salient new facts:
mem.add(f"user: {user_msg}\nassistant: {answer}", user_id=session_id)
```

## The `MEMORY_BACKEND` pattern (shipped in every scaffold)

Every scaffold ships `memory.py` (`memory.ts` in TypeScript): an **opt-in, zero-dependency-by-default** long-term memory module, mirroring the tracing pattern. It stays a no-op unless `MEMORY_BACKEND` is set, so `--fake` and the smoke tests stay hermetic.

```python
# memory.py — get_memory() returns None unless MEMORY_BACKEND is set
MEMORY_BACKEND=local     # a built-in zero-dep JSONL keyword store (offline)
MEMORY_USER=default      # the stable key memory is scoped by (spans sessions)
MEMORY_DIR=~/.agent-builder/memory
```

The **`local`** backend is a real, offline-testable store: per-user JSONL facts with keyword-overlap retrieval. The adapter's `run_turn` calls `recall(query)` before the turn, `inject()`s the hits into the prompt (emitting a `recalled N memory item(s)` status event), and `remember(user_msg, answer)` after — so a fact stored in one session is recalled in another (memory is scoped by `MEMORY_USER`, not the session id). Each scaffold's smoke tests prove this cross-session recall offline.

To wire an external layer, extend `get_memory()`'s `mem0` branch (or add `zep`): it returns any object with `recall(query, k)` / `remember(user_msg, answer)`. The `contract`, injection, and env-gating stay identical; only the store changes. Document `MEMORY_BACKEND` and any store URL/keys in `.env.example`.

> **Contract note:** the shipped `local` backend is deliberately naive (append every exchange, term-overlap recall). For production, swap in mem0/Zep for salient-fact extraction, dedup, and contradiction invalidation — the write-policy cautions below still apply.

## Cautions

- **Write policy, not just reads.** Naively appending every turn poisons recall. Extract salient facts, dedup, and prefer a layer that invalidates contradictions (Zep) over an append-only log.
- **Scope by user/session.** Namespace memory by user id; never let one user's memories surface for another.
- **Privacy & secrets.** Long-term memory is a PII store — honor deletion, and never write API keys, tokens, or credentials into it.
- **Horizontal scaling.** In-memory session state doesn't survive a second replica; a persistent store (or sticky sessions) is required to scale out — see deployment-guide.md.
- **Local/small models.** Memory retrieval needs embeddings; offline setups need a local embedding endpoint or memory disabled (prompting-guide.md §8).
