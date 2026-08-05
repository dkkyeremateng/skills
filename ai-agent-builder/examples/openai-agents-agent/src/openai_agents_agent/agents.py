"""Agent construction (OpenAI Agents SDK).

`build_agent` returns a configured `agents.Agent` in one of two modes:

- **real** — a model string (cloud OpenAI, using the default client + Responses
  API) or an `OpenAIChatCompletionsModel` over a custom `AsyncOpenAI` client for
  any OpenAI-compatible endpoint (`OPENAI_API_BASE`).
- **fake** — `_FakeModel`, a minimal `Model` implementation that runs fully
  offline (no key): it streams a deterministic reply and never calls tools, so
  the smoke tests and `--prompt --fake` path are hermetic.

The SDK's built-in tracing uploads to OpenAI and needs a key, so we disable it
here (the scaffold's own `tracing.py` handles OpenTelemetry). The demo tools are
plain typed functions from `tools.py`, wrapped with `function_tool`.
"""

import os

from agents import (
    Agent,
    OpenAIChatCompletionsModel,
    Runner,
    Tool,
    function_tool,
    set_tracing_disabled,
)
from agents.items import ModelResponse
from agents.models.interface import Model
from agents.usage import Usage
from openai.types.responses import (
    Response,
    ResponseCompletedEvent,
    ResponseOutputMessage,
    ResponseOutputText,
    ResponseTextDeltaEvent,
)

# Aliased: the `think` bool param of build_agent would otherwise shadow the fn.
from .tools import current_date, word_count
from .tools import think as think_tool

# The SDK's default tracing exporter posts to OpenAI and errors without a key;
# disable it once at import (our tracing.py provides OpenTelemetry instead).
set_tracing_disabled(True)

AGENT_NAME = "assistant"
INSTRUCTIONS = (
    "You are a helpful assistant. Use the available tools when they help answer "
    "the question; otherwise answer directly. Keep answers concise."
)
# Appended only when reasoning is enabled (see build_agent(think=...)).
THINK_INSTRUCTION = (
    " Before acting, call the `think` tool to record your plan or how you are "
    "weighing the request; it is a private scratchpad that changes nothing."
)
_FAKE_REPLY = "FAKE-OK: canned reply from the offline fake model."

# Wrap the plain tool functions once (kept plain in tools.py for unit testing).
TOOLS: list[Tool] = [function_tool(word_count), function_tool(current_date)]


def _fake_message(text: str) -> ResponseOutputMessage:
    return ResponseOutputMessage(
        id="msg_fake",
        type="message",
        role="assistant",
        status="completed",
        content=[ResponseOutputText(text=text, type="output_text", annotations=[])],
    )


def _fake_response(text: str) -> Response:
    # model_construct skips validation of the many unused Response fields.
    return Response.model_construct(
        id="resp_fake",
        created_at=0.0,
        model="offline-fake",
        object="response",
        output=[_fake_message(text)],
        usage=None,
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
        instructions=None,
        metadata={},
        temperature=None,
        top_p=None,
        error=None,
        incomplete_details=None,
        status="completed",
    )


class _FakeModel(Model):
    """Offline model: deterministic reply, no tools, no network."""

    async def get_response(self, *args, **kwargs) -> ModelResponse:
        return ModelResponse(output=[_fake_message(_FAKE_REPLY)], usage=Usage(), response_id="fake")

    async def stream_response(self, *args, **kwargs):
        # Stream the reply as one text delta, then the required terminal event.
        yield ResponseTextDeltaEvent(
            content_index=0,
            delta=_FAKE_REPLY,
            item_id="msg_fake",
            output_index=0,
            sequence_number=0,
            type="response.output_text.delta",
            logprobs=[],
        )
        yield ResponseCompletedEvent(
            response=_fake_response(_FAKE_REPLY),
            sequence_number=1,
            type="response.completed",
        )

    def get_retry_advice(self, *args, **kwargs):
        return None

    async def close(self) -> None:
        pass


def _real_model(model: str | None = None):
    """A model for cloud OpenAI or any OpenAI-compatible endpoint.

    Env-only cloud setup: return the model-name string and let the SDK's default
    client read `OPENAI_API_KEY` itself. A custom endpoint OR a stored credential
    gets an explicit `AsyncOpenAI` wrapped in `OpenAIChatCompletionsModel` (Chat
    Completions is the most widely supported surface across proxies and local
    servers).
    """
    from . import auth

    # explicit arg -> stored credential (/login) -> OPENAI_* env. See auth.resolve.
    name, base_url, api_key = auth.resolve(model)
    # A stored key MUST be handed to an explicit client. Returning the bare model
    # name here would let the SDK's default client read OPENAI_API_KEY from the
    # environment instead — silently ignoring the credential the user just logged
    # in with, and 401-ing on the wrong one.
    if base_url or auth.get():
        from openai import AsyncOpenAI

        client = AsyncOpenAI(
            api_key=api_key or auth.PLACEHOLDER_KEY,
            **({"base_url": base_url} if base_url else {}),
        )
        return OpenAIChatCompletionsModel(model=name, openai_client=client)
    return name


def build_agent(fake: bool = False, model: str | None = None, think: bool = True) -> Agent:
    """Construct the agent. ``fake`` swaps in the offline model; ``model``
    overrides ``OPENAI_MODEL`` for a live model (ignored in fake mode). ``think``
    adds a no-op ``think`` scratchpad tool (surfaced as 💭 reasoning by the
    adapter) plus a prompt line asking the model to use it; ``think=False`` omits
    both, so there is no thinking cost."""
    the_model = _FakeModel() if fake else _real_model(model)
    tools = TOOLS + [function_tool(think_tool)] if think else TOOLS
    instructions = INSTRUCTIONS + THINK_INSTRUCTION if think else INSTRUCTIONS
    return Agent(name=AGENT_NAME, instructions=instructions, model=the_model, tools=tools)


# Instruction for the standalone summarizer used by /compact. It condenses the
# older turns of a conversation into a compact recap that seeds the next turn in
# place of the full history, so the running context (and ctx%) shrinks while the
# thread stays coherent.
SUMMARY_SYSTEM_PROMPT = (
    "You compress a conversation into a compact briefing so it can continue with "
    "less context. Preserve everything future turns need: the user's goals and "
    "open questions, key facts and decisions, tool findings, and any conclusions "
    "or next steps. Drop pleasantries and redundancy. Write terse notes "
    "(bullet-style is fine), not prose, in the third person. Do not invent facts."
)


def _render_transcript(items) -> str:
    """Flatten a running-input list into a plain transcript for the summarizer.
    Tolerant of the plain dicts we store and of any item objects the SDK's
    to_input_list() may hand back."""
    lines: list[str] = []
    for it in items:
        if isinstance(it, dict):
            role = it.get("role") or it.get("type") or "item"
            content = it.get("content", "")
        else:
            role = getattr(it, "role", None) or getattr(it, "type", "") or "item"
            content = getattr(it, "content", "")
        text = content if isinstance(content, str) else str(content)
        text = text.strip()
        if text:
            lines.append(f"{role}: {text}")
    return "\n".join(lines)


async def summarize_messages(items, model: str | None = None) -> str:
    """Summarize a run of conversation items into a compact recap string. Builds a
    bare, tool-less summarizer agent over the real model and runs it once."""
    agent = Agent(
        name="summarizer",
        instructions=SUMMARY_SYSTEM_PROMPT,
        model=_real_model(model),
        tools=[],
    )
    result = await Runner.run(agent, _render_transcript(items))
    return str(result.final_output or "")
