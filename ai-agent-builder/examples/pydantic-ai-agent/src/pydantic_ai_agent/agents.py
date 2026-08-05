"""Agent construction (Pydantic AI).

`build_agent` returns a configured `pydantic_ai.Agent` in one of two modes:

- **real** — an `OpenAIChatModel` pointed at OpenAI or any OpenAI-compatible
  endpoint (honoring the `OPENAI_*` env contract).
- **fake** — Pydantic AI's built-in `TestModel`, which runs fully offline with
  no API key. We pin it to a deterministic reply and disable tool calls so the
  smoke tests and `--prompt --fake` path are hermetic and reproducible.

The demo tools are plain typed functions from `tools.py`; Pydantic AI turns the
signature into the tool schema and the docstring into its description.
"""

import os

from pydantic_ai import Agent

from .tools import current_date, word_count
from .tools import think as think_tool  # aliased: `think` the param shadows it below

AGENT_NAME = "assistant"
INSTRUCTIONS = (
    "You are a helpful assistant. Use the available tools when they help answer "
    "the question; otherwise answer directly. Keep answers concise."
)
# Appended to the instructions only when the `think` tool is available, so the
# model is never told to use a tool it wasn't given.
_THINK_GUIDANCE = (
    " Before acting, call the `think` tool to note your plan and reasoning. Keep "
    "those notes brief; they are your private scratchpad, not the answer."
)
# Deterministic offline reply — mirrors the other scaffolds' FAKE-OK canary.
_FAKE_REPLY = "FAKE-OK: canned reply from the offline fake model."

TOOLS = [word_count, current_date]


def _real_model(model: str | None = None):
    """An OpenAIChatModel for OpenAI or any OpenAI-compatible server.

    Credentials resolve through `auth.resolve`: an explicit argument, then the
    stored credential (`/login`), then `OPENAI_MODEL` / `OPENAI_API_KEY` /
    `OPENAI_API_BASE`. The key defaults to `"dummy"` when a base URL is set
    (local servers ignore it).
    """
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    from . import auth

    # explicit arg -> stored credential (/login) -> OPENAI_* env. See auth.resolve.
    name, base_url, api_key = auth.resolve(model)
    if base_url:
        provider = OpenAIProvider(base_url=base_url, api_key=api_key or "dummy")
    else:
        provider = OpenAIProvider(api_key=api_key or "")
    return OpenAIChatModel(name, provider=provider)


def build_agent(fake: bool = False, model: str | None = None, think: bool = True) -> Agent:
    """Construct the agent. ``fake`` swaps in the offline TestModel; ``model``
    overrides ``OPENAI_MODEL`` for a live client (ignored in fake mode).

    ``think`` gates the `think` scratchpad tool (its calls render as 💭 panels)
    and its prompt guidance; off → the agent acts directly with no thinking cost.
    """
    if fake:
        from pydantic_ai.models.test import TestModel

        the_model = TestModel(custom_output_text=_FAKE_REPLY, call_tools=[])
    else:
        the_model = _real_model(model)
    tools = [*TOOLS, think_tool] if think else TOOLS
    instructions = INSTRUCTIONS + _THINK_GUIDANCE if think else INSTRUCTIONS
    # `instructions=`, not `system_prompt=`: a system prompt is baked into the
    # first request of the stored history, and pydantic-ai only re-adds one when
    # the history is empty — so /compact (which rewrites that first message)
    # would strip it permanently. Instructions are re-applied every request.
    return Agent(the_model, name=AGENT_NAME, instructions=instructions, tools=tools)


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


def _render_transcript(messages: list) -> str:
    """Flatten ModelMessages to a plain ``role: text`` transcript for summarizing."""
    lines: list[str] = []
    for msg in messages:
        role = "assistant" if type(msg).__name__ == "ModelResponse" else "user"
        for part in getattr(msg, "parts", []):
            content = getattr(part, "content", None)
            if content:
                lines.append(f"{role}: {content}")
    return "\n".join(lines)


async def summarize_messages(messages: list, model: str | None = None) -> str:
    """Summarize a list of ModelMessages into a compact briefing (real model call)."""
    agent = Agent(_real_model(model), name="summarizer", system_prompt=SUMMARY_SYSTEM_PROMPT)
    result = await agent.run(_render_transcript(messages))
    return result.output
