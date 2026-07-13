# OpenAI Agents SDK Build Guide

The OpenAI Agents SDK (`openai-agents`) is a lightweight, production-minded framework — the successor to the experimental Swarm. Core primitives: **agents**, **handoffs** (delegate control to another agent), **guardrails** (input/output validation), **sessions**, and built-in tracing. Reach for it for OpenAI-centric agents, simple multi-agent handoff patterns, or when you want minimal ceremony with first-class guardrails. Model-agnostic via any OpenAI-compatible endpoint.

## Install

```toml
# pyproject.toml (relevant deps)
dependencies = [
    "openai-agents>=0.1,<1",
    "python-dotenv>=1.0",
]
```

Pin the major version. The SDK is pre-1.0 but positioned production-ready.

## Project layout

Same shape as the other scaffolds — `agents.py` (agent construction), `adapter.py` (stream → `AgentEvent`), `tools.py`, `events.py`, plus the shared `tui.py`/`main.py`/`sessions.py`/`pricing.py`/`tracing.py`.

## Single agent

```python
# src/<pkg>/agents.py
import os
from agents import Agent, OpenAIChatCompletionsModel, function_tool, set_tracing_disabled
from .tools import word_count, current_date

set_tracing_disabled(True)   # SDK's built-in tracing uploads to OpenAI + needs a key; use OTel instead

INSTRUCTIONS = "You are a helpful assistant. Use tools when they help; keep answers concise."

def _real_model(model: str | None = None):
    name = model or os.environ.get("OPENAI_MODEL") or "gpt-4.1-mini"
    base_url = os.environ.get("OPENAI_API_BASE")
    if base_url:                                 # OpenAI-compatible endpoint
        from openai import AsyncOpenAI
        client = AsyncOpenAI(base_url=base_url, api_key=os.environ.get("OPENAI_API_KEY") or "dummy")
        return OpenAIChatCompletionsModel(model=name, openai_client=client)
    return name                                  # cloud: default client reads OPENAI_API_KEY

agent = Agent(
    name="assistant",
    instructions=INSTRUCTIONS,
    model=_real_model(),
    tools=[function_tool(word_count), function_tool(current_date)],
)
```

`instructions` is a plain string (safe from `.format()` brace traps — prompting-guide.md §7). Run with `await Runner.run(agent, "hi")` or stream with `Runner.run_streamed(...)`.

## Tools

Wrap any typed, docstring'd function with `function_tool` — the signature becomes the JSON schema, the docstring the description:

```python
# src/<pkg>/tools.py — kept as plain functions (directly unit-testable)
def word_count(text: str) -> int:
    """Count the number of words in the given text."""
    return len(text.split())

# agents.py: tools=[function_tool(word_count), ...]
```

Gate a sensitive tool with `needs_approval=True` (surfaces an interruption to approve/reject before it runs). Give each agent only the tools its role needs (prompting-guide.md §3).

## Multi-agent: handoffs

The SDK's native multi-agent primitive is the **handoff** — an agent transfers the whole conversation to another agent:

```python
from agents import Agent

spanish = Agent(name="Spanish agent", instructions="You only respond in Spanish.")
english = Agent(name="English agent", instructions="You only respond in English.")
triage = Agent(
    name="Triage",
    instructions="Hand off to the agent for the user's language.",
    handoffs=[spanish, english],     # names/handoff_description drive selection
)
```

Write each agent's `name` / `handoff_description` as routing criteria (prompting-guide.md §2). For a tool-style sub-agent that returns control (rather than handing it off), use `agent.as_tool(...)` instead.

## Structured output & guardrails

- **Structured output**: set `output_type=MyPydanticModel` on the agent; `result.final_output` is a validated instance (prompting-guide.md §9).
- **Guardrails** (a differentiator): `input_guardrails=[...]` run before the agent and can trip a "tripwire" to block malicious/off-topic input; `output_guardrails=[...]` validate the result. This is the SDK's structural place for the safety layers in prompting-guide.md §9 — enforce there, not in the prompt.

## Sessions & memory

The `Agent` is stateless. Two options:

```python
# Manual (what the scaffold does — no extra dependency):
result = Runner.run_streamed(agent, history + [{"role": "user", "content": user_msg}])
history = result.to_input_list()          # full conversation, feed back next turn

# Or a hosted Session (OpenAI Conversations / Responses) via Runner.run(..., session=...).
```

For cross-session long-term memory, see memory-guide.md.

## Streaming (for TUI/CLI wiring)

`Runner.run_streamed(agent, input).stream_events()` yields a typed event stream — map it onto the `AgentEvent` contract with `isinstance`:

```python
# src/<pkg>/adapter.py
from agents import RawResponsesStreamEvent, Runner, RunItemStreamEvent
from openai.types.responses import ResponseTextDeltaEvent

result = Runner.run_streamed(agent, input_items)
async for ev in result.stream_events():
    if isinstance(ev, RawResponsesStreamEvent):
        if isinstance(ev.data, ResponseTextDeltaEvent) and ev.data.delta:
            yield token(ev.data.delta)                       # streamed answer text
    elif isinstance(ev, RunItemStreamEvent):
        if ev.name == "tool_called":
            raw = ev.item.raw_item                           # ResponseFunctionToolCall
            yield tool_start(raw.name, raw.arguments, raw.call_id)
        elif ev.name == "tool_output":
            cid = ev.item.raw_item.get("call_id")            # raw_item is a dict here
            yield tool_end(cid, ev.item.output)
        elif ev.name == "reasoning_item_created":
            yield reasoning(ev.item.raw_item)
# after the stream: result.final_output, result.to_input_list(),
# result.context_wrapper.usage (.input_tokens / .output_tokens / .input_tokens_details.cached_tokens)
```

## MCP servers

Attach MCP servers directly on the agent:

```python
from agents.mcp import MCPServerStdio

server = MCPServerStdio(params={"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "/workspace"]})
async with server:
    agent = Agent(name="assistant", instructions="...", mcp_servers=[server])
    result = await Runner.run(agent, "...")
```

Give each agent only the servers its role needs; gate destructive MCP tools behind approval.

## Tracing

The SDK ships a **built-in tracing dashboard**, but it uploads to OpenAI and needs a key — so the scaffold calls `set_tracing_disabled(True)` and uses its own OpenTelemetry `tracing.py` instead (observability-guide.md). To use the native dashboard on OpenAI-key deployments, remove that call.

## OpenAI-compatible endpoints (hosted proxies + local LLMs)

Any OpenAI-compatible server works (vLLM, llama.cpp, Ollama, LM Studio, OpenRouter, Together, Groq). Wrap a custom `AsyncOpenAI` client in `OpenAIChatCompletionsModel` (Chat Completions is the most widely supported surface across proxies; the default Responses API may not be):

```python
from openai import AsyncOpenAI
from agents import OpenAIChatCompletionsModel

client = AsyncOpenAI(base_url="http://localhost:8080/v1", api_key="dummy")
model = OpenAIChatCompletionsModel(model="qwen2.5-7b-instruct", openai_client=client)
```

Honor the env contract: `OPENAI_MODEL`, `OPENAI_API_KEY`, optional `OPENAI_API_BASE` (key defaults to `"dummy"` when a base URL is set). Small-model discipline: prompting-guide.md §5–6, §8.

## Offline fake (no TestModel — implement the Model interface)

Unlike Pydantic AI, the SDK ships no public test model, so the scaffold's `--fake` mode is a tiny `Model`:

```python
from agents.models.interface import Model
from agents.items import ModelResponse
from agents.usage import Usage
from openai.types.responses import (
    Response, ResponseCompletedEvent, ResponseOutputMessage, ResponseOutputText, ResponseTextDeltaEvent,
)

class _FakeModel(Model):
    async def get_response(self, *a, **k):
        return ModelResponse(output=[_fake_message("FAKE-OK ...")], usage=Usage(), response_id="fake")
    async def stream_response(self, *a, **k):
        yield ResponseTextDeltaEvent(content_index=0, delta="FAKE-OK ...", item_id="msg", output_index=0,
                                     sequence_number=0, type="response.output_text.delta", logprobs=[])
        yield ResponseCompletedEvent(response=_fake_response("FAKE-OK ..."), sequence_number=1,
                                     type="response.completed")   # REQUIRED terminal event
    def get_retry_advice(self, *a, **k): return None
    async def close(self): pass
```

`stream_response` MUST end with a `ResponseCompletedEvent` (the SDK builds its result from it); build the `Response` with `Response.model_construct(...)` to skip validating the many unused fields. This keeps `--fake`, the smoke tests, and CI fully offline.
