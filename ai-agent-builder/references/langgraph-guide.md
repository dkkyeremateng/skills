# LangGraph Build Guide

Low-level graph runtime for stateful, long-running agents. Use for custom control flow, durable execution, checkpoint/resume, human-in-the-loop gates, and single sophisticated agents.

- Docs: https://docs.langchain.com/oss/python/langgraph/overview
- Version to pin: `langgraph>=1.0,<2.0`
- Runnable scaffold: copy `examples/langgraph-agent/` (relative to SKILL.md) instead of regenerating — see SKILL.md Phase 4.

## Install

```toml
# pyproject.toml (relevant deps)
dependencies = [
    "langgraph>=1.0,<2.0",
    "langchain>=1.0,<2.0",
    "langchain-openai>=1.0",   # or langchain-anthropic
    "python-dotenv>=1.0",
]
```

## Project layout

```
<project>/
├── pyproject.toml
├── .env.example              # OPENAI_API_KEY=
├── src/<pkg>/
│   ├── __init__.py
│   ├── graph.py              # build_graph() -> compiled graph (+ State schema)
│   ├── tools.py              # Tool functions
│   ├── adapter.py            # graph -> AgentEvent stream (run_turn)
│   ├── events.py             # the AgentEvent contract
│   ├── memory.py             # opt-in long-term memory (MEMORY_BACKEND)
│   ├── sessions.py           # transcript persistence (list / resume)
│   ├── pricing.py            # context windows + token cost
│   ├── tracing.py            # env-gated OpenTelemetry layer
│   ├── tui.py                # Textual console
│   └── main.py               # interface entry (see interface-guide.md)
├── eval/                     # dataset + runner + CI gate
└── tests/test_smoke.py       # offline smoke test
```

## Pattern A — Prebuilt ReAct agent (default for a single tool-using agent)

```python
# src/<pkg>/graph.py
from langchain.agents import create_agent          # 1.x API (verified against langchain 1.3)
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver

from .tools import search_web, read_file  # plain functions with docstrings + type hints

def build_graph(model: str = "gpt-4.1-mini"):
    return create_agent(
        model=ChatOpenAI(model=model),
        tools=[search_web, read_file],
        system_prompt="You are a precise research assistant. Cite sources.",
        checkpointer=MemorySaver(),          # per-session memory; swap for SqliteSaver to persist
    )
```

(`langgraph.prebuilt.create_react_agent(llm, tools=..., prompt=...)` still imports but is the legacy spelling; prefer `create_agent`.)

Invoke with a thread id — this is what gives conversational memory:

```python
graph = build_graph()
config = {"configurable": {"thread_id": "session-1"}}
result = graph.invoke({"messages": [{"role": "user", "content": "hi"}]}, config)
print(result["messages"][-1].content)
```

## Pattern B — Custom StateGraph (branching, loops, multi-step workflows)

The scaffold keeps its state schema in `graph.py`; split it into its own
`state.py`, as below, once the schema grows domain fields of its own.

```python
# src/<pkg>/state.py
from typing import Annotated, TypedDict
from langgraph.graph.message import add_messages

class AppState(TypedDict):
    messages: Annotated[list, add_messages]
    draft: str            # any domain fields you need
    approved: bool
```

```python
# src/<pkg>/graph.py
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from .state import AppState

def research(state: AppState):
    ...  # LLM call or tool use
    return {"draft": "..."}

def review(state: AppState):
    ...
    return {"approved": True}

def route_after_review(state: AppState) -> str:
    return "publish" if state["approved"] else "research"   # loop back on rejection

def publish(state: AppState):
    return {"messages": [{"role": "ai", "content": state["draft"]}]}

def build_graph():
    g = StateGraph(AppState)
    g.add_node(research)
    g.add_node(review)
    g.add_node(publish)
    g.add_edge(START, "research")
    g.add_edge("research", "review")
    g.add_conditional_edges("review", route_after_review, ["publish", "research"])
    g.add_edge("publish", END)
    return g.compile(checkpointer=MemorySaver())
```

## Tools

Any typed, docstring'd Python function is a tool:

```python
# src/<pkg>/tools.py
def search_web(query: str) -> str:
    """Search the web and return the top results as text."""
    ...
```

## MCP servers

Wrap any MCP server's tools with `langchain-mcp-adapters` and pass them to the agent like local tools:

```python
# uv pip install langchain-mcp-adapters
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.agents import create_agent

client = MultiServerMCPClient({
    "filesystem": {
        "command": "npx",
        "args": ["-y", "@modelcontextprotocol/server-filesystem", "/workspace"],
        "transport": "stdio",
    },
    # remote server instead: {"url": "https://host/mcp", "transport": "streamable_http"}
})
tools = await client.get_tools()          # async; call once at startup
agent = create_agent(model=llm, tools=tools)
```

Give each agent only the servers its role needs (tool separation — prompting-guide.md §3); gate destructive MCP tools behind human approval (see below). Point `.env` at servers via your own vars, e.g. `MCP_FILESYSTEM_ROOT`.

## Multi-agent (supervisor pattern)

Each specialist is a compiled subgraph; a supervisor node routes:

```python
from langchain.agents import create_agent

researcher = create_agent(model=llm, tools=[search_web], system_prompt="You research.")
writer = create_agent(model=llm, tools=[], system_prompt="You write reports.")

def supervisor(state):
    # LLM decides next worker; return {"next": "researcher" | "writer" | "done"}
    ...

g = StateGraph(AppState)
g.add_node("supervisor", supervisor)
g.add_node("researcher", researcher)   # subgraph as node
g.add_node("writer", writer)
g.add_conditional_edges("supervisor", lambda s: s["next"],
                        {"researcher": "researcher", "writer": "writer", "done": END})
g.add_edge("researcher", "supervisor")
g.add_edge("writer", "supervisor")
g.add_edge(START, "supervisor")
```

> **Tool separation forces delegation.** Give the supervisor only planning/aggregation tools; each specialist gets its own selective list. If the supervisor holds a specialist's tools it will use them directly and never route. The supervisor's prompt MUST enumerate the exact routing values (`"researcher"`, `"writer"`, `"done"`) with one concrete example — prompting-guide.md §2–3.

## Human-in-the-loop

```python
from langgraph.types import interrupt, Command

def approval_gate(state: AppState):
    answer = interrupt({"draft": state["draft"], "question": "Approve?"})  # pauses graph
    return {"approved": answer == "yes"}

# resume later (same thread_id):
graph.invoke(Command(resume="yes"), config)
```

Requires a checkpointer. This is the pattern for approval gates in TUIs: the interrupt payload surfaces in the stream; resume with `Command(resume=...)`.

## Streaming (for TUI/CLI wiring)

```python
# token-level
async for chunk, metadata in graph.astream(inputs, config, stream_mode="messages"):
    if chunk.content:
        yield chunk.content

# node-level progress
async for update in graph.astream(inputs, config, stream_mode="updates"):
    ...  # {"node_name": {...state delta...}}
```

## Persistence beyond memory

- `langgraph-checkpoint-sqlite` → `SqliteSaver.from_conn_string("state.db")` for cross-restart resume.
- `Store` (e.g. `InMemoryStore`) for long-term cross-thread memory.

## OpenAI-compatible endpoints (hosted proxies + local LLMs)

Point `ChatOpenAI` at any OpenAI-compatible endpoint — vLLM, llama.cpp, Ollama, LM Studio, hosted proxies (OpenRouter, Together, Groq):

```python
import os
# Use `or` (not .get's default) so an empty env value still falls back —
# python-dotenv loads a blank `OPENAI_MODEL=` line as "", not as absent.
llm = ChatOpenAI(
    model=os.environ.get("OPENAI_MODEL") or "local-model",
    base_url=os.environ.get("OPENAI_API_BASE") or "http://localhost:8080/v1",
    api_key=os.environ.get("OPENAI_API_KEY") or "dummy",
)
```

Ollama native alternative: `langchain-ollama` → `ChatOllama(model="qwen3")`. Small-model discipline (selective tools, chunked tool outputs, anti-looping and stop-criteria prompt blocks): prompting-guide.md §5–6, §8.

## Offline smoke test (no API key)

```python
# tests/test_smoke.py
from langgraph.graph import StateGraph, MessagesState, START, END

def mock_llm(state: MessagesState):
    return {"messages": [{"role": "ai", "content": "hello world"}]}

def test_graph_roundtrip():
    g = StateGraph(MessagesState)
    g.add_node(mock_llm)
    g.add_edge(START, "mock_llm")
    g.add_edge("mock_llm", END)
    graph = g.compile()
    out = graph.invoke({"messages": [{"role": "user", "content": "hi"}]})
    assert out["messages"][-1].content == "hello world"
```

For fake/offline mode, note that `langchain_core` fake chat models do not support `bind_tools` (raises `NotImplementedError` as of langchain-core 1.4) — so a fake `create_agent` path won't work with tools attached. The verified pattern (used by `examples/langgraph-agent/`): `build_graph(fake=True)` compiles a minimal `StateGraph(MessagesState)` with one deterministic node, sharing the same checkpointer setup, so tests still exercise a real compiled graph + thread config.
