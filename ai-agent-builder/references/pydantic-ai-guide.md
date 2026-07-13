# Pydantic AI Build Guide

Pydantic AI is a type-safe agent framework: model-agnostic, Pydantic-native **structured outputs** (validation + self-correcting retries), dependency injection, and first-class **testing** (`TestModel`/`FunctionModel`) so agents run fully offline in CI. Reach for it when the agent must return typed/validated data, when type safety and testability matter, or as a lightweight single-agent default.

## Install

```toml
# pyproject.toml (relevant deps)
dependencies = [
    "pydantic-ai>=1.0,<3",
    "python-dotenv>=1.0",
]
```

`uv pip install pydantic-ai` pulls the OpenAI, Anthropic, Gemini, etc. model backends. Pin the major version.

## Project layout

Same shape as the other scaffolds — `agents.py` (agent construction), `adapter.py` (stream → `AgentEvent`), `tools.py`, `events.py`, plus the shared `tui.py`/`main.py`/`sessions.py`/`pricing.py`/`tracing.py`.

## Single agent

```python
# src/<pkg>/agents.py
import os
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from .tools import word_count, current_date

INSTRUCTIONS = "You are a helpful assistant. Use tools when they help; keep answers concise."

def _real_model(model: str | None = None):
    name = model or os.environ.get("OPENAI_MODEL") or "gpt-4.1-mini"
    base_url = os.environ.get("OPENAI_API_BASE")
    if base_url:
        provider = OpenAIProvider(base_url=base_url, api_key=os.environ.get("OPENAI_API_KEY") or "dummy")
    else:
        provider = OpenAIProvider(api_key=os.environ.get("OPENAI_API_KEY") or "")
    return OpenAIChatModel(name, provider=provider)

agent = Agent(
    _real_model(),
    name="assistant",
    system_prompt=INSTRUCTIONS,
    tools=[word_count, current_date],
)
```

`system_prompt` is a plain string (safe from `.format()` brace traps — prompting-guide.md §7). A model string like `"openai:gpt-4.1-mini"` also works when you don't need a custom provider/base URL.

## Tools

Any typed, docstring'd function is a tool — pass it in `tools=[...]` or decorate:

```python
# src/<pkg>/tools.py
def word_count(text: str) -> int:
    """Count the number of words in the given text."""
    return len(text.split())
```

```python
@agent.tool_plain            # no dependencies
def current_date() -> str:
    """Return today's date in ISO format."""
    ...

@agent.tool                  # receives RunContext[Deps] for injected dependencies
def lookup(ctx: RunContext[Deps], id: str) -> str:
    """Look something up."""
    ...
```

The signature becomes the JSON schema; the docstring becomes the description (write it as routing criteria). Pydantic AI validates tool arguments and, on a validation error, feeds a retry prompt back to the model automatically.

## Structured output (the differentiator)

Set `output_type=` to a Pydantic model (or a union, or a scalar) and the run returns a **validated instance** — the framework re-asks the model on a schema miss:

```python
from pydantic import BaseModel

class Report(BaseModel):
    title: str
    facts: list[str]

agent = Agent(model, output_type=Report)
result = await agent.run("Summarize ACME's 2025 results")
report: Report = result.output          # already validated
```

Prefer this over prompt-only "return JSON" instructions (prompting-guide.md §9). Native structured output is the primary mechanism; Pydantic AI *is* the validation/retry layer.

## Sessions & memory

`Agent` is stateless. Carry conversation context by passing the previous run's messages back:

```python
result1 = await agent.run("My name is Sam.")
result2 = await agent.run("What's my name?", message_history=result1.all_messages())
```

Cache `all_messages()` per session id in the adapter and thread it into each run. For cross-session long-term memory, see memory-guide.md.

## Streaming (for TUI/CLI wiring)

`agent.run_stream_events(...)` yields one flat stream of typed events — the cleanest thing to map onto the `AgentEvent` contract:

```python
# src/<pkg>/adapter.py
from pydantic_ai import (
    Agent, AgentRunResultEvent, FunctionToolCallEvent, FunctionToolResultEvent,
    PartDeltaEvent, PartStartEvent, RetryPromptPart, TextPart, TextPartDelta,
    ThinkingPart, ThinkingPartDelta,
)

async with agent.run_stream_events(user_msg, message_history=history or None) as stream:
    async for ev in stream:
        if isinstance(ev, PartDeltaEvent):
            if isinstance(ev.delta, TextPartDelta):
                yield token(ev.delta.content_delta)              # streamed answer text
            elif isinstance(ev.delta, ThinkingPartDelta):
                yield reasoning(ev.delta.content_delta)          # reasoning models
        elif isinstance(ev, FunctionToolCallEvent):
            call = ev.part                                       # .tool_name / .args / .tool_call_id
            yield tool_start(call.tool_name, call.args, call.tool_call_id)
        elif isinstance(ev, FunctionToolResultEvent):
            part = ev.part                                       # ToolReturnPart or RetryPromptPart
            ok = not isinstance(part, RetryPromptPart)
            yield tool_end(part.tool_call_id, getattr(part, "content", part), ok)
        elif isinstance(ev, AgentRunResultEvent):
            result = ev.result
            history = result.all_messages()                     # persist for the next turn
            usage = result.usage                                # .input_tokens/.output_tokens/.cache_read_tokens
```

Use `isinstance` (not string class-name checks) so the type checker narrows the event union. The tool loop runs internally, so call/result events arrive between the model turns. `result.output` holds the final answer (or the validated `output_type`).

## Reasoning

Reasoning models emit `ThinkingPart` deltas (mapped above). `TestModel` doesn't, so the offline fake injects one deterministic reasoning event; a `think=False` flag drops the trace entirely.

## Offline fake & tests (built-in)

Pydantic AI ships test models — no custom fake client needed, and no network:

```python
from pydantic_ai.models.test import TestModel

# Deterministic canned reply, tool calls disabled — the scaffold's --fake mode:
agent = Agent(TestModel(custom_output_text="FAKE-OK: ...", call_tools=[]), tools=[...])

# Exercise a specific tool path in a unit test:
agent = Agent(TestModel(call_tools=["word_count"]), tools=[word_count])
```

`FunctionModel(function=..., stream_function=...)` gives full control when you need to script an exact response sequence. This is why the scaffold's `--fake` mode and smoke tests are hermetic.

## Multi-agent

Wrap an agent as a tool of another (delegation), or call sub-agents from a tool. Give each its own selective tool list and a routing-quality description (prompting-guide.md §2–3):

```python
search_agent = Agent(model, name="searcher", system_prompt="Web research specialist.", tools=[web_search])

@orchestrator.tool
async def delegate_search(ctx: RunContext[Deps], task: str) -> str:
    """Delegate a self-contained web-research task to the search specialist."""
    r = await search_agent.run(task, usage=ctx.usage)          # share the usage tally
    return r.output
```

Pass `usage=ctx.usage` so token counts aggregate across the whole run.

## MCP servers

Pydantic AI has first-class MCP client support; attach servers as toolsets:

```python
# uv pip install 'pydantic-ai-slim[mcp]'  (or the full pydantic-ai)
from pydantic_ai.mcp import MCPServerStdio, MCPServerStreamableHTTP

server = MCPServerStdio("npx", args=["-y", "@modelcontextprotocol/server-filesystem", "/workspace"])
agent = Agent(model, toolsets=[server])
async with agent:                                              # opens/closes MCP connections
    result = await agent.run("...")
```

Give each agent only the servers its role needs; gate destructive MCP tools behind approval.

## OpenAI-compatible endpoints (hosted proxies + local LLMs)

Any OpenAI-compatible server works (vLLM, llama.cpp, Ollama, LM Studio, OpenRouter, Together, Groq) — pass `base_url` via `OpenAIProvider`:

```python
model = OpenAIChatModel(
    "qwen2.5-7b-instruct",
    provider=OpenAIProvider(base_url="http://localhost:8080/v1", api_key="dummy"),
)
```

Honor the env contract: `OPENAI_MODEL`, `OPENAI_API_KEY`, optional `OPENAI_API_BASE` (key defaults to `"dummy"` when a base URL is set). Small-model discipline: prompting-guide.md §5–6, §8.

## Human-in-the-loop

Gate a sensitive tool by requiring approval before it runs: raise from the tool to pause, surface the request to your UI, and re-run with the decision in `deps` — or, for a durable pause/resume, back the agent with Temporal (Pydantic AI has native Temporal integration) so an approval can outlive the process.
