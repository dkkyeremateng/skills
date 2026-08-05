"""Crew definition: two-agent sequential pipeline (researcher -> writer).

`build_crew(fake=True)` swaps both agents' LLM for a deterministic offline
fake that still drives CrewAI's real sequential execution loop — kickoff,
agent executor, task context passing — with zero network access.
"""

from __future__ import annotations

import os
from typing import Any

from crewai import LLM, Agent, BaseLLM, Crew, Process, Task

from .tools import current_date, word_count

DEFAULT_MODEL = "gpt-4.1-mini"


class FakeLLM(BaseLLM):
    """Deterministic in-process stand-in for offline runs and tests.

    Subclasses CrewAI's custom-LLM base class (a Pydantic ABC; ``model`` is a
    required field). Returns ReAct-formatted text so the CrewAgentExecutor
    parses it as a final answer on the first iteration. Declining function
    calling keeps the executor on the plain-text path, which every CrewAI
    version supports without a provider SDK.
    """

    def call(  # pyright: ignore[reportIncompatibleMethodOverride]  -- CrewAI's BaseLLM.call signature varies across versions; we intentionally accept dict messages
        self,
        messages: str | list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        callbacks: list[Any] | None = None,
        available_functions: dict[str, Any] | None = None,
        from_task: Any = None,
        from_agent: Any = None,
        response_model: Any = None,
    ) -> str:
        role = getattr(from_agent, "role", None) or "agent"
        task = getattr(from_task, "description", "") if from_task else ""
        text = (
            f"Thought: I am {role}, producing a deterministic offline answer.\n"
            f"Final Answer: FAKE-OK [{role}] {task}".rstrip()
        )
        # Honor executor-scoped stop sequences the way native providers do.
        # NOTE: ``_apply_stop_words`` is a private API on CrewAI's ``BaseLLM``.
        # It has been stable across CrewAI 0.100-1.30 but may break if
        # ``BaseLLM`` refactors its stop-word logic. If a future CrewAI
        # version breaks this call, catch ``AttributeError`` and fall back
        # to ``text`` unchanged.
        return self._apply_stop_words(text)

    def supports_function_calling(self) -> bool:
        return False  # force the plain-text (ReAct) execution path

    def supports_stop_words(self) -> bool:
        return True  # applied in call() via _apply_stop_words()


def _make_llm(fake: bool = False, model: str | None = None) -> BaseLLM:
    """Build the LLM: cloud OpenAI, local OpenAI-compatible, or fake.

    An explicit ``model`` (e.g. from the TUI's /model override) wins over the
    ``OPENAI_MODEL`` env var, which wins over ``DEFAULT_MODEL``.
    """
    if fake:
        return FakeLLM(model="fake-llm")
    from . import auth

    # explicit arg -> stored credential (/login) -> OPENAI_* env. See auth.resolve.
    model, base_url, api_key = auth.resolve(model, default_model=DEFAULT_MODEL)
    if base_url:
        # Any OpenAI-compatible endpoint (llama.cpp / Ollama / vLLM / LM Studio /
        # hosted proxies). provider="openai" routes to the native OpenAI SDK path
        # WITHOUT validating the model name against crewai's model catalog —
        # an "openai/<model>" prefix would be rejected for unknown model ids.
        return LLM(
            model=model.removeprefix("openai/"),
            provider="openai",
            base_url=base_url,
            api_key=api_key or "dummy",
        )
    return LLM(model=model, api_key=api_key)


def build_crew(fake: bool = False, model: str | None = None) -> Crew:
    """Build a fresh two-agent sequential crew. Tasks are templated on {topic}."""
    llm = _make_llm(fake, model)

    researcher = Agent(
        role="Senior Research Analyst",
        goal="Find accurate, well-organized information on {topic}",
        backstory="A meticulous analyst who verifies every claim before reporting it.",
        tools=[word_count, current_date],
        llm=llm,
        verbose=False,
    )
    writer = Agent(
        role="Technical Writer",
        goal="Produce a clear, concise summary of {topic}",
        backstory="Turns raw research notes into crisp, readable prose.",
        llm=llm,
        verbose=False,
    )

    research_task = Task(
        description="Research {topic}. Gather the key facts a reader should know.",
        expected_output="A bullet list of key facts about {topic}.",
        agent=researcher,
    )
    write_task = Task(
        description="Write a short summary of {topic} based on the research.",
        expected_output="A concise paragraph summarizing {topic}.",
        agent=writer,
        context=[research_task],  # writer consumes the research output
    )

    return Crew(
        agents=[researcher, writer],
        tasks=[research_task, write_task],
        process=Process.sequential,
        memory=False,  # no embedding / vector-store calls; offline mode stays network-silent
        verbose=False,
    )
