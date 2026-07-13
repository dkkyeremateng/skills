"""Agent construction (Microsoft Agent Framework).

`build_agent(fake=...)` is the single customization point for the agent itself:
instructions, tools, model wiring. Interfaces never import chat clients — they
only consume `adapter.run_turn`.
"""

import logging
import os

from agent_framework import (
    Agent,
    BaseChatClient,
    ChatResponse,
    ChatResponseUpdate,
    Content,
    Message,
    ResponseStream,
    tool,
)

from .tools import current_date, word_count
from .tools import think as think_tool  # aliased: `think` the param shadows it below


class _DropFakeToolWarning(logging.Filter):
    """Silence one expected warning.

    The offline fake client is a bare ``BaseChatClient`` with no function-
    invocation layer, so building an Agent around it logs "does not support
    function invoking". That is correct — the fake never calls tools — and the
    message only ever fires for the fake path (real OpenAI clients carry the
    layer), so we drop just that line to keep offline output clean.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        return "does not support function invoking" not in record.getMessage()


logging.getLogger("agent_framework").addFilter(_DropFakeToolWarning())

INSTRUCTIONS = (
    "You are a concise, helpful assistant. Use the provided tools when they help "
    "answer the question; otherwise answer directly."
)

# Appended to the instructions only when the `think` tool is available, so the
# model is never told to use a tool it wasn't given.
_THINK_GUIDANCE = (
    " Before acting, call the `think` tool to note your plan and reasoning. "
    "Keep those notes brief; they are your private scratchpad, not the answer."
)

_FAKE_REPLY = "FAKE-OK: canned reply from the offline fake model."


class _FakeChatClient(BaseChatClient):
    """Deterministic in-process chat client for offline runs and tests.

    Subclasses the framework's ``BaseChatClient`` and returns a fixed answer for
    every turn — no provider, no network, no API key.

    ``_inner_get_response`` is intentionally a **plain (non-async) method**: the
    framework awaits its return value for non-streaming calls but expects a
    ``ResponseStream`` returned *directly* for streaming calls. An ``async def``
    (whose call returns a coroutine) satisfies the non-streaming path but breaks
    streaming, where the runtime calls ``.map()`` on the return value without
    awaiting it. So both branches return an object: an awaitable for
    non-streaming, a ``ResponseStream`` for streaming.
    """

    def _inner_get_response(self, *, messages, stream, options, **kwargs):
        if stream:

            async def _stream():
                await self._validate_options(options)
                # Two chunks so the streaming/token path is exercised offline.
                yield ChatResponseUpdate(
                    role="assistant", contents=[Content.from_text("FAKE-OK: ")]
                )
                yield ChatResponseUpdate(
                    role="assistant",
                    contents=[Content.from_text("canned reply from the offline fake model.")],
                )

            return ResponseStream(_stream())

        async def _response():
            await self._validate_options(options)
            return ChatResponse(
                messages=[Message("assistant", [Content.from_text(_FAKE_REPLY)])]
            )

        return _response()


def _real_client(model: str | None = None):
    from agent_framework.openai import OpenAIChatCompletionClient

    model = model or os.environ.get("OPENAI_MODEL") or "gpt-4.1-mini"
    base_url = os.environ.get("OPENAI_API_BASE")
    if base_url:
        # Local endpoints (llama.cpp / Ollama / LM Studio) or hosted proxies
        # (OpenRouter, Together, Groq, vLLM serve). The key defaults to "dummy"
        # because local servers ignore it.
        return OpenAIChatCompletionClient(
            model=model,
            base_url=base_url,
            api_key=os.environ.get("OPENAI_API_KEY") or "dummy",
        )
    return OpenAIChatCompletionClient(
        model=model, api_key=os.environ.get("OPENAI_API_KEY") or ""
    )


def build_agent(fake: bool = False, model: str | None = None, think: bool = True) -> Agent:
    """Build the agent. The chat client is stateless; conversation memory lives
    in the ``AgentSession`` the adapter threads through each turn.

    ``model`` overrides ``OPENAI_MODEL`` for a live client (ignored in fake mode).
    Tools are wrapped with ``approval_mode="never_require"`` so the agent runs
    them without a human approval gate — appropriate for these read-only demo
    tools. Gate or omit any tool with side effects.

    ``think`` gates the no-op `think` scratchpad tool (and its prompt guidance):
    with reasoning on, the agent can record a plan the adapter surfaces as a 💭
    panel; off, the tool and guidance are omitted so there is no thinking cost."""
    client = _FakeChatClient() if fake else _real_client(model)
    tools = [
        tool(word_count, approval_mode="never_require"),
        tool(current_date, approval_mode="never_require"),
    ]
    instructions = INSTRUCTIONS
    if think:
        tools.append(tool(think_tool, approval_mode="never_require"))
        instructions += _THINK_GUIDANCE
    return Agent(
        client=client,
        name="assistant",
        instructions=instructions,
        tools=tools,
    )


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


def _render_transcript(messages) -> str:
    """Flatten a list of framework Messages into a plain transcript for the
    summarizer (``role: text`` per message)."""
    lines: list[str] = []
    for m in messages:
        text = (getattr(m, "text", "") or "").strip()
        if text:
            lines.append(f"{getattr(m, 'role', 'user')}: {text}")
    return "\n".join(lines)


async def summarize_messages(messages, model: str | None = None) -> str:
    """Summarize a run of conversation messages into a compact recap string, via a
    one-off real-client call (no Agent/tools)."""
    client = _real_client(model)
    resp = await client.get_response([
        Message("system", [Content.from_text(SUMMARY_SYSTEM_PROMPT)]),
        Message("user", [Content.from_text(_render_transcript(messages))]),
    ])
    return resp.text or ""
