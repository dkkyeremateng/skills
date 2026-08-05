"""Supervisor multi-agent graph.

Topology: START -> supervisor -> (researcher | writer | done). Each specialist
returns to the supervisor, which re-decides; when the writer has produced an
answer the supervisor routes to END. The conditional-edge map and the routing
values the supervisor emits ("researcher", "writer", "done") must match exactly
(checklist.md §4).

- Real mode: an LLM supervisor with **structured routing output** picks the next
  node; the researcher is a ReAct agent owning ``web_search``; the writer is a
  ReAct agent with no tools. Tool separation forces delegation (prompting-guide
  §3): the supervisor holds no tools and cannot research itself.
- Fake mode: a deterministic graph (no network/key) that routes
  researcher -> writer -> done, emits a scripted search tool call + result, and
  produces a "FAKE-OK" report — so the whole multi-agent path is exercised
  offline. Messages are tagged ``[supervisor]`` / ``[researcher]`` / ``[writer]``
  so the adapter can attribute events to the emitting agent.
"""

import os
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph

from .prompts import RESEARCHER_PROMPT, SUPERVISOR_PROMPT, WRITER_PROMPT
from .tools import RESEARCHER_TOOLS

ROUTES = ("researcher", "writer", "done")


class TeamState(MessagesState):
    """Shared conversation plus the supervisor's routing decision."""

    next: str


def _route(state: TeamState) -> str:
    return state.get("next", "done")


def _current_turn(messages: list) -> list:
    """The messages from the latest user message onward.

    The thread is checkpointed, so routing decisions must look at the turn in
    progress only — scanning the whole history would see the previous turn's
    work and skip straight to "done".
    """
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            return messages[i:]
    return messages


# ---- fake (offline) team -------------------------------------------------

def _fake_team(think: bool = True, checkpointer=None):
    def supervisor(state: TeamState):
        msgs = _current_turn(state["messages"])
        has_research = any("[researcher]" in getattr(m, "content", "") for m in msgs)
        has_writing = any("[writer]" in getattr(m, "content", "") for m in msgs)
        nxt = "researcher" if not has_research else ("writer" if not has_writing else "done")
        extra = (
            {"reasoning_content": f"Facts gathered={has_research}; drafted={has_writing} -> {nxt}."}
            if think else {}
        )
        return {"next": nxt, "messages": [AIMessage(content=f"[supervisor] route -> {nxt}", additional_kwargs=extra)]}

    def researcher(state: TeamState):
        # Scripted: one search tool call + its result, then the reported findings.
        call = AIMessage(
            content="[researcher] searching",
            tool_calls=[{"name": "web_search", "args": {"query": "ACME"}, "id": "search_1"}],
        )
        result = ToolMessage(
            content="ACME Corp was founded in 1987; 2025 revenue was $4.2B.",
            tool_call_id="search_1", name="web_search",
        )
        findings = AIMessage(content="[researcher] Found: ACME was founded in 1987; 2025 revenue $4.2B.")
        return {"messages": [call, result, findings]}

    def writer(state: TeamState):
        return {"messages": [AIMessage(
            content="[writer] FAKE-OK: ACME Corp, founded in 1987, reported $4.2B in 2025 revenue.")]}

    g = StateGraph(TeamState)
    g.add_node("supervisor", supervisor)
    g.add_node("researcher", researcher)
    g.add_node("writer", writer)
    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", _route,
                            {"researcher": "researcher", "writer": "writer", "done": END})
    g.add_edge("researcher", "supervisor")
    g.add_edge("writer", "supervisor")
    return g.compile(checkpointer=checkpointer or MemorySaver())


# ---- real team -----------------------------------------------------------

def _real_team(model: str | None = None, checkpointer=None):
    from langchain.agents import create_agent
    from langchain_core.messages import SystemMessage
    from langchain_openai import ChatOpenAI
    from pydantic import BaseModel, SecretStr

    from . import auth

    # explicit arg -> stored credential (/login) -> OPENAI_* env. See auth.resolve.
    name, base_url, api_key = auth.resolve(model)
    llm = ChatOpenAI(
        model=name,
        base_url=base_url,
        api_key=SecretStr(api_key) if api_key else None,
        # langchain-openai only auto-enables usage on streamed chunks for the
        # default OpenAI base URL, so without this every token/cost figure is
        # zero against a proxy or local server (and auto-compaction, which keys
        # off input tokens, never fires).
        stream_usage=True,
    )

    class Route(BaseModel):
        next: Literal["researcher", "writer", "done"]

    router = llm.with_structured_output(Route)
    # Specialists as ReAct sub-agents; only the researcher owns a tool.
    researcher = create_agent(model=llm, tools=RESEARCHER_TOOLS, system_prompt=RESEARCHER_PROMPT)
    writer = create_agent(model=llm, tools=[], system_prompt=WRITER_PROMPT)

    def supervisor(state: TeamState):
        decision = router.invoke([SystemMessage(content=SUPERVISOR_PROMPT), *state["messages"]])
        nxt = decision.next  # type: ignore[union-attr]
        return {"next": nxt, "messages": [AIMessage(content=f"[supervisor] route -> {nxt}")]}

    g = StateGraph(TeamState)
    g.add_node("supervisor", supervisor)
    g.add_node("researcher", researcher)
    g.add_node("writer", writer)
    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", _route,
                            {"researcher": "researcher", "writer": "writer", "done": END})
    g.add_edge("researcher", "supervisor")
    g.add_edge("writer", "supervisor")
    return g.compile(checkpointer=checkpointer or MemorySaver())


def build_graph(
    fake: bool = False,
    model: str | None = None,
    think: bool = True,
    checkpointer=None,
):
    """Return a compiled supervisor team graph. ``fake=True`` needs no network."""
    return (
        _fake_team(think, checkpointer)
        if fake
        else _real_team(model, checkpointer)
    )


def _make_llm(model: str | None = None):
    """Construct the OpenAI-compatible chat model from env (cloud or local).
    Used by the standalone summarizer (compaction)."""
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
# team's shared thread stays coherent.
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
