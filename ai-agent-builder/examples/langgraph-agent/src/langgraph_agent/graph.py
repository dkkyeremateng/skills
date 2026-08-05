"""Agent graph definitions.

``build_graph(fake=False)`` returns a compiled LangGraph graph with an
in-memory checkpointer (``MemorySaver``), so every invocation that reuses a
``thread_id`` continues the same conversation.

- Real mode: a ReAct tool-calling agent (``langchain.agents.create_agent``,
  the LangChain/LangGraph 1.x API) backed by any OpenAI-compatible endpoint,
  cloud or local.
- Fake mode: a deterministic single-node ``StateGraph`` whose reply always
  contains the marker "FAKE-OK". It still runs through a real compiled graph
  with the same checkpointer semantics — no network, no API key.
  (``GenericFakeChatModel`` in the installed langchain-core does not support
  ``bind_tools``, so it cannot drive the ReAct agent; this custom graph is
  the documented fallback.)
"""

import os

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph

from .tools import TOOLS
from .tools import think as think_tool  # aliased: `think` the param shadows it below

SYSTEM_PROMPT = (
    "You are a concise, precise assistant. Use the available tools when they "
    "help; otherwise answer directly."
)

# Appended to the system prompt only when the `think` tool is available, so the
# model is never told to use a tool it wasn't given.
_THINK_GUIDANCE = (
    "\n\nBefore acting, call the `think` tool to note your plan and reasoning. "
    "Keep those notes brief; they are your private scratchpad, not the answer."
)


def _build_fake_graph(think: bool = True, checkpointer=None):
    """Deterministic offline graph: a real compiled StateGraph + checkpointer."""

    def respond(state: MessagesState):
        last = state["messages"][-1]
        # additional_kwargs carries the model's chain-of-thought exactly where
        # a real reasoning model puts it; the adapter surfaces it as a
        # ``reasoning`` event through the same code path (no fake-only branch).
        # think=False omits it, mirroring a run with reasoning disabled.
        extra = (
            {"reasoning_content": "Considering the request and forming a concise answer."}
            if think else {}
        )
        return {"messages": [AIMessage(
            content=f"FAKE-OK: you said {last.content!r}",
            additional_kwargs=extra,
        )]}

    g = StateGraph(MessagesState)
    g.add_node("respond", respond)
    g.add_edge(START, "respond")
    g.add_edge("respond", END)
    return g.compile(checkpointer=checkpointer or MemorySaver())


def _make_llm(model: str | None = None):
    """Construct the OpenAI-compatible chat model from env (cloud or local).
    Shared by the ReAct agent and the standalone summarizer (compaction)."""
    from langchain_openai import ChatOpenAI
    from pydantic import SecretStr

    from . import auth

    # explicit arg -> stored credential (/login) -> OPENAI_* env. See auth.resolve.
    name, base_url, api_key = auth.resolve(model)
    return ChatOpenAI(
        model=name,
        base_url=base_url,
        api_key=SecretStr(api_key) if api_key else None,
        # langchain-openai only auto-enables usage on streamed chunks for the
        # default OpenAI base URL, so without this every token/cost figure is
        # zero against a proxy or local server (and auto-compaction, which keys
        # off input tokens, never fires).
        stream_usage=True,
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
    """Flatten a message list into a plain transcript for the summarizer."""
    lines: list[str] = []
    for m in messages:
        role = getattr(m, "type", m.__class__.__name__)
        content = m.content if isinstance(m.content, str) else str(m.content)
        content = content.strip()
        if not content:
            tcs = getattr(m, "tool_calls", None)
            if tcs:
                content = "(called: " + ", ".join(
                    tc.get("name", "?") for tc in tcs
                ) + ")"
            else:
                continue
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


async def summarize_messages(messages, model: str | None = None) -> str:
    """Summarize a run of conversation messages into a compact recap string."""
    llm = _make_llm(model)
    resp = await llm.ainvoke([
        SystemMessage(content=SUMMARY_SYSTEM_PROMPT),
        HumanMessage(content=_render_transcript(messages)),
    ])
    return resp.content if isinstance(resp.content, str) else str(resp.content)


def _build_real_graph(model: str | None = None, think: bool = True, checkpointer=None):
    from langchain.agents import create_agent

    llm = _make_llm(model)
    # With reasoning on, give the agent the `think` scratchpad tool (its calls
    # render as 💭 panels) and tell it to use it; off, omit both so it acts
    # directly with no thinking cost.
    tools = [*TOOLS, think_tool] if think else TOOLS
    system_prompt = SYSTEM_PROMPT + _THINK_GUIDANCE if think else SYSTEM_PROMPT
    return create_agent(
        model=llm,
        tools=tools,
        system_prompt=system_prompt,
        checkpointer=checkpointer or MemorySaver(),
    )


def build_graph(
    fake: bool = False,
    model: str | None = None,
    think: bool = True,
    checkpointer=None,
):
    """Return a compiled graph. ``fake=True`` needs no network or API key.

    ``think`` gates reasoning: in real mode it adds the `think` scratchpad tool
    (surfaced as 💭 panels) and its prompt guidance; in fake mode it shapes the
    fake graph's scripted reasoning_content. Off in either mode → no 💭 trace.

    ``checkpointer`` lets the caller share one conversation across graphs built
    with different settings — switching model or toggling thinking rebuilds the
    graph, and a fresh checkpointer here would silently drop the history."""
    return (
        _build_fake_graph(think, checkpointer)
        if fake
        else _build_real_graph(model, think, checkpointer)
    )
