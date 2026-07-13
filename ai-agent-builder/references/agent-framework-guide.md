# Microsoft Agent Framework Build Guide

Open, multi-language framework (Microsoft) for **production-grade agents and multi-agent workflows** in **Python and .NET**. It is the successor to Semantic Kernel and AutoGen — the recommended foundation for new agents on the Microsoft stack. Choose it when the user wants a Microsoft/.NET-aligned, production-oriented agent, is migrating from AutoGen/Semantic Kernel, or asks for it by name.

- Docs: https://github.com/microsoft/agent-framework · https://learn.microsoft.com/en-us/agent-framework/
- Versions to pin: `agent-framework>=1.11,<2`, `agent-framework-openai>=1.10,<2`
- Runnable scaffold: copy `examples/agent-framework-agent/` (relative to SKILL.md) instead of regenerating — see SKILL.md Phase 4.

Everything is async — entrypoints use `asyncio.run(main())`.

## Install

```toml
dependencies = [
    "agent-framework>=1.11,<2",         # core: Agent, tool, Content, BaseChatClient, workflows
    "agent-framework-openai>=1.10,<2",  # OpenAIChatClient / OpenAIChatCompletionClient
    "python-dotenv>=1.0",
]
```

The OpenAI clients live in the separate `agent-framework-openai` package and are lazily re-exported from `agent_framework.openai`. Azure clients are in `agent_framework.azure` (`agent-framework-azure`).

## Project layout

```
<project>/
├── pyproject.toml
├── .env.example                 # OPENAI_API_KEY= / OPENAI_MODEL= / OPENAI_API_BASE=
├── src/<pkg>/
│   ├── __init__.py
│   ├── agents.py                # build_agent()
│   ├── tools.py
│   └── main.py                  # interface entry (see interface-guide.md)
└── tests/test_smoke.py
```

## Single agent

```python
# src/<pkg>/agents.py
from agent_framework import Agent, tool
from agent_framework.openai import OpenAIChatCompletionClient

from .tools import search_web

def build_agent(model: str = "gpt-4.1-mini") -> Agent:
    client = OpenAIChatCompletionClient(model=model)   # uses OPENAI_API_KEY; for a
    # local/proxy target pass base_url=os.environ["OPENAI_API_BASE"] explicitly (the
    # skill's env contract is OPENAI_API_BASE) — see agents.py / OpenAI-compatible §.
    return Agent(
        client=client,
        name="assistant",
        instructions="You are a precise research assistant.",
        tools=[tool(search_web, approval_mode="never_require")],
    )
```

Two OpenAI clients: **`OpenAIChatCompletionClient`** (Chat Completions API — the default, broadest compatibility) and **`OpenAIChatClient`** (Responses API — richer reasoning/tool surface). Both take `model=`, `api_key=`, `base_url=`.

Run one turn:

```python
agent = build_agent()
result = await agent.run("What's the capital of France?")   # AgentResponse
print(result.text)                                          # the answer
```

`Agent` is **stateless** — it holds no conversation history between `run` calls. Memory lives in a `session` (below).

## Tools

Plain Python functions become tools. The docstring is the tool description; type hints (optionally `Annotated[..., Field(description=...)]`) become the JSON schema. Wrap with `@tool` or the `tool()` function:

```python
from typing import Annotated
from agent_framework import tool
from pydantic import Field

@tool(approval_mode="never_require")   # "always_require" pauses for human approval
def get_weather(
    location: Annotated[str, Field(description="City to look up.")],
) -> str:
    """Get the current weather for a location."""
    return f"Sunny in {location}."
```

`tool()` is also callable as a wrapper — `tool(get_weather, approval_mode="never_require")` — which keeps the underlying function plain (and unit-testable) in `tools.py`. **`approval_mode` defaults to requiring approval**, which pauses execution; set `"never_require"` for read-only tools, keep the default (or `"always_require"`) for anything with side effects. Tools may also be passed per-run: `agent.run(q, tools=[...])`.

## Sessions & memory

A session carries conversation history across turns:

```python
session = agent.create_session(session_id="chat-42")
await agent.run("My name is Ada.", session=session)
r = await agent.run("What's my name?", session=session)   # remembers "Ada"
```

`create_session()` (or `AgentSession()`) uses an in-memory history provider by default; the raw history is at `session.state[InMemoryHistoryProvider.DEFAULT_SOURCE_ID]["messages"]`. Cache one session per conversation id in your adapter and thread it through every `run`.

## Streaming (for TUI/CLI wiring)

`agent.run(msg, stream=True, session=...)` returns an async-iterable `ResponseStream` of `AgentResponseUpdate`s. Each update carries a list of `Content` items; the content's **`.type`** drives rendering:

```python
async for update in agent.run(user_msg, stream=True, session=session):
    for content in update.contents or []:
        if content.type == "text":
            emit_token(content.text)                    # streamed answer text
        elif content.type == "text_reasoning":
            emit_reasoning(content.text)                # model thinking (reasoning models)
        elif content.type == "function_call":
            emit_tool_start(content.call_id, content.name, content.arguments)
        elif content.type == "function_result":
            emit_tool_end(content.call_id, content.result, content.exception)
        elif content.type == "usage":
            add_usage(content.usage_details)            # {"input_token_count", "output_token_count", ...}
```

The agent auto-executes tools between model turns, so `function_call`/`function_result` contents arrive on the same stream (pair them on `call_id`). `update.text` is a convenience that concatenates the update's text contents. This is exactly what `examples/agent-framework-agent/src/agent_framework_agent/adapter.py` maps onto the shared `AgentEvent` contract — reuse it.

## Reasoning

Reasoning models surface their thinking as `text_reasoning` contents (see the streaming loop above), interleaved before the answer text. Enable/tune it per provider through options, not framework flags — e.g. for OpenAI gpt-5:

```python
agent = Agent(client=OpenAIChatClient(model="gpt-5"), instructions="...",
              default_options={"reasoning": {"effort": "high", "summary": "detailed"}})
```

Options are passed through to the provider verbatim, so use the provider's own reasoning parameters. To *display*-toggle the trace (as the scaffold's `/toggle_thinking` does), gate the `text_reasoning` events in your adapter rather than changing model config.

## Multi-agent

**Pattern A — agent-as-tool (orchestrator/specialists, recommended for delegation):**

```python
writer = Agent(client=client, name="WriterAgent", instructions="You write short copy.")
writer_tool = writer.as_tool(
    name="creative_writer",
    description="Generate taglines, slogans, or short copy",   # routing criterion
    arg_name="request",
)
coordinator = Agent(
    client=client, name="Coordinator",
    instructions="Delegate writing tasks to the creative_writer tool.",
    tools=[writer_tool],
)
result = await coordinator.run("Create a tagline for a coffee shop")
```

The orchestrator's `tools` should hold only the `as_tool()` wrappers (plus pure planning helpers) — giving it the specialists' own tools bypasses delegation. Routing is driven by each tool's `description=`; write it as a routing criterion, not a biography — prompting-guide.md §2–3.

**Pattern B — workflows (graph orchestration for fixed/branching control flow):**

```python
from agent_framework import WorkflowBuilder

workflow = (
    WorkflowBuilder()
    .add_edge(researcher, writer)          # nodes are agents or Executors
    .add_edge(writer, reviewer)
    .build()
)
```

`WorkflowBuilder` supports `add_edge`, `add_chain`, `add_fan_out_edges`/`add_fan_in_edges`, `add_switch_case_edge_group`, and `add_multi_selection_edge_group` for branching/parallel graphs; custom steps subclass `Executor`. Prefer workflows over agent-as-tool when control flow is fixed, branching, or needs checkpointing.

## MCP servers

MCP tools plug straight into `Agent(tools=[...])`:

```python
from agent_framework import MCPStdioTool   # or MCPStreamableHTTPTool / MCPWebsocketTool

mcp = MCPStdioTool(name="playwright", command="npx", args=["@playwright/mcp@latest", "--headless"])
agent = Agent(client=client, name="web_assistant", instructions="...", tools=[mcp])
```

## OpenAI-compatible endpoints (hosted proxies + local LLMs)

Any OpenAI-compatible server works (vLLM, llama.cpp, Ollama, LM Studio, OpenRouter, Together, Groq). Pass `base_url` directly — unlike some clients, no explicit capability/model-info declaration is required:

```python
client = OpenAIChatCompletionClient(
    model="qwen2.5-7b-instruct",
    base_url="http://localhost:8080/v1",
    api_key="dummy",                       # local servers ignore it
)
```

Honor the env contract: `OPENAI_MODEL`, `OPENAI_API_KEY`, optional `OPENAI_API_BASE` (key defaults to `"dummy"` when a base URL is set). Small-model discipline: prompting-guide.md §5–6, §8.

## Offline smoke test (no API key)

There is no built-in replay client — subclass `BaseChatClient` and return canned content. **`_inner_get_response` must be a plain (non-async) method:** the runtime awaits its return value for non-streaming calls but expects a `ResponseStream` returned *directly* for streaming (an `async def` returns a coroutine and breaks the streaming path).

```python
from agent_framework import (
    Agent, BaseChatClient, ChatResponse, ChatResponseUpdate, Content, Message, ResponseStream,
)

class FakeChatClient(BaseChatClient):
    def _inner_get_response(self, *, messages, stream, options, **kwargs):
        if stream:
            async def _s():
                await self._validate_options(options)
                yield ChatResponseUpdate(role="assistant", contents=[Content.from_text("FAKE-OK")])
            return ResponseStream(_s())
        async def _r():
            await self._validate_options(options)
            return ChatResponse(messages=[Message("assistant", [Content.from_text("FAKE-OK")])])
        return _r()

async def test_agent_roundtrip():
    agent = Agent(client=FakeChatClient(), name="assistant", instructions="be brief")
    result = await agent.run("hi")
    assert result.text == "FAKE-OK"
```

Building an `Agent` around a bare `BaseChatClient` logs "does not support function invoking" — expected (the fake never calls tools). Drop just that record with a `logging.Filter` on the `agent_framework` logger if it clutters offline output; real OpenAI clients never emit it. See `examples/agent-framework-agent/src/agent_framework_agent/agents.py` for the full pattern.
