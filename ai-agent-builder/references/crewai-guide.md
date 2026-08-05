# CrewAI Build Guide

High-level role-based multi-agent framework. Use for agent teams with defined roles (researcher/writer/reviewer), sequential or hierarchical task pipelines, and event-driven Flows. Fastest path to a working multi-agent system.

- Docs: https://docs.crewai.com/en/introduction
- Version to pin: `crewai>=1.15,<2.0`
- Runnable scaffold: copy `examples/crewai-agent/` (relative to SKILL.md) instead of regenerating — see SKILL.md Phase 4.

## Install

```toml
dependencies = [
    "crewai>=1.15,<2.0",
    "crewai-tools>=0.60",     # only if built-in tools needed (SerperDevTool, etc.)
    "python-dotenv>=1.0",
]
```

Model selection is env-driven (LiteLLM under the hood): set `OPENAI_API_KEY` (default) or `MODEL=anthropic/claude-...` + provider key. Per-agent override: `Agent(llm="gpt-4.1-mini", ...)`.

Verified constraints (crewai 1.15):
- Requires Python `>=3.10,<3.14` — pin `requires-python` accordingly; a 3.14 interpreter is rejected at install.
- Offline/CI hardening: set `CREWAI_DISABLE_TELEMETRY=true`, `OTEL_SDK_DISABLED=true`, **and** `CREWAI_TESTING=true` — the last one gates the first-run trace-consent flow, which otherwise prints panels to stdout and blocks up to 20s on an interactive prompt.

## Project layout

```
<project>/
├── pyproject.toml
├── .env.example                 # OPENAI_API_KEY=, SERPER_API_KEY=
├── src/<pkg>/
│   ├── __init__.py
│   ├── crew.py                  # build_crew() -> Crew (agents + tasks live here)
│   ├── tools.py                 # custom tools
│   ├── adapter.py               # crew events -> AgentEvent stream (run_turn)
│   ├── events.py                # the AgentEvent contract
│   ├── memory.py                # opt-in long-term memory (MEMORY_BACKEND)
│   ├── sessions.py              # transcript persistence (list / resume)
│   ├── pricing.py               # context windows + token cost
│   ├── tracing.py               # env-gated OpenTelemetry layer
│   ├── tui.py                   # Textual console
│   └── main.py                  # interface entry (see interface-guide.md)
├── eval/                        # dataset + runner + CI gate
└── tests/test_smoke.py

Split `crew.py` into `agents.py` + `tasks.py` once the roster outgrows one file.
```

(`crewai create crew <name>` scaffolds a YAML-config variant; hand-rolled Python as below is equally supported and easier to review.)

## Core pattern — Crew

```python
# src/<pkg>/agents.py
from crewai import Agent
from .tools import search_tool

researcher = Agent(
    role="Senior Research Analyst",
    goal="Find accurate, current information on {topic}",
    backstory="A meticulous analyst who always cites sources.",
    tools=[search_tool],
    memory=True,
    respect_context_window=True,
    verbose=False,
)

writer = Agent(
    role="Technical Writer",
    goal="Produce a clear, structured report",
    backstory="Turns raw research into crisp prose.",
    verbose=False,
)
```

```python
# src/<pkg>/tasks.py
from crewai import Task
from .agents import researcher, writer

research_task = Task(
    description="Research {topic}. Gather at least 5 sourced facts.",
    expected_output="Bullet list of facts with source URLs.",
    agent=researcher,
)

write_task = Task(
    description="Write a report on {topic} from the research.",
    expected_output="A markdown report with sections and citations.",
    agent=writer,
    context=[research_task],          # receives research output
)
```

```python
# src/<pkg>/crew.py
from crewai import Crew, Process
from .agents import researcher, writer
from .tasks import research_task, write_task

def build_crew() -> Crew:
    return Crew(
        agents=[researcher, writer],
        tasks=[research_task, write_task],
        process=Process.sequential,     # or Process.hierarchical + manager_llm="gpt-4.1"
        memory=True,
    )

# run: build_crew().kickoff(inputs={"topic": "..."}).raw
```

Hierarchical: set `process=Process.hierarchical` and `manager_llm=...`; a manager agent assigns tasks and aggregates.

> **Tool separation forces delegation.** Attach tools per-agent and keep every list selective. In hierarchical mode the manager must hold NO worker tools or it will do the work itself instead of assigning it. Distinct, verbatim-quotable `role` strings are what the manager routes on — prompting-guide.md §2–3.

## Custom tools

```python
# src/<pkg>/tools.py
from crewai.tools import tool

@tool("Search the web")
def search_tool(query: str) -> str:
    """Search the web for the query and return top results."""
    ...
```

Code execution: use E2B/Modal sandboxes — built-in `allow_code_execution` is deprecated.

## MCP servers

Expose an MCP server's tools to a crew with `MCPServerAdapter` (from `crewai-tools[mcp]`). The adapter is a context manager — build and `kickoff` the crew inside its `with` block so the connection stays open:

```python
# uv pip install 'crewai-tools[mcp]'
from crewai import Agent
from crewai_tools import MCPServerAdapter
from mcp import StdioServerParameters

params = StdioServerParameters(
    command="npx",
    args=["-y", "@modelcontextprotocol/server-filesystem", "/workspace"],
)
with MCPServerAdapter(params) as mcp_tools:
    agent = Agent(role="...", goal="...", backstory="...", tools=mcp_tools)
    # build the crew and call kickoff() here, still inside the with block
```

Remote servers use SSE / Streamable HTTP params instead of `StdioServerParameters`. Give each agent only the servers its role needs (tool separation — prompting-guide.md §3); gate destructive MCP tools behind human approval.

## Structured output

```python
from pydantic import BaseModel

class Report(BaseModel):
    title: str
    facts: list[str]

write_task = Task(..., output_pydantic=Report)
result = crew.kickoff(inputs={...})
report = result.pydantic   # validated Report
```

## Flows — event-driven orchestration (crews + arbitrary code)

Use a Flow when the workflow mixes deterministic code with crew runs, needs branching/loops, or persists state:

```python
from crewai.flow.flow import Flow, listen, router, start
from pydantic import BaseModel

class PipelineState(BaseModel):
    topic: str = ""
    report: str = ""
    score: int = 0

class ReportFlow(Flow[PipelineState]):
    @start()
    def ingest(self):
        self.state.topic = self.state.topic or "AI agents"

    @listen(ingest)
    def produce(self):
        self.state.report = build_crew().kickoff(inputs={"topic": self.state.topic}).raw

    @router(produce)
    def gate(self):
        self.state.score = grade(self.state.report)      # any python
        return "done" if self.state.score >= 7 else "retry"

    @listen("retry")
    def rework(self):
        ...

ReportFlow().kickoff(inputs={"topic": "LangGraph vs CrewAI"})
```

## Human-in-the-loop

`Task(..., human_input=True)` pauses for console confirmation before the task result is accepted. For TUIs, prefer gating in a Flow `@router` and prompting through your own UI instead.

## Streaming / progress events (for TUI wiring)

`kickoff()` is synchronous. Two options:

1. **Callbacks** — `Crew(step_callback=on_step, task_callback=on_task)`; push into a queue read by the UI.
2. **Event bus** — subscribe to typed events:

```python
from crewai.events import crewai_event_bus
from crewai.events.types.agent_events import AgentExecutionStartedEvent

@crewai_event_bus.on(AgentExecutionStartedEvent)
def on_agent_start(source, event):
    emit_to_ui(f"agent started: {event.agent.role}")
```

Run `kickoff` off the UI thread: `await asyncio.to_thread(crew.kickoff, inputs=...)` (see interface-guide.md).

**Cancellation is not free here.** A worker thread cannot be killed and CrewAI has
no cancel API, so a turn the user abandons (Esc, or a consumer that stops
reading) keeps running the crew to completion — spending tokens, writing to
long-term memory, and holding its handlers on the *process-global* event bus,
where the next turn receives the abandoned crew's tool events. Closing the
generator is not enough on its own. Signal a `threading.Event` when the stream
is abandoned, and:

- have the emit helper drop events once it is set (this also avoids
  `loop.call_soon_threadsafe` on a loop that has since closed);
- unsubscribe the bus handlers in the generator's `finally`, not only at the end
  of `kickoff` — a zombie crew would otherwise keep them registered;
- raise from `step_callback` / `task_callback` to unwind the crew, which bounds
  it to the step already in flight rather than the whole pipeline;
- treat that unwind as a cancellation, not an error: no error event (nobody is
  watching) and nothing persisted from the abandoned exchange.

`examples/crewai-agent/tests/test_cancel.py` drives this with a crew that steps
until told to stop — the difference is invisible offline otherwise, because a
fake crew finishes instantly.

## OpenAI-compatible endpoints (hosted proxies + local LLMs)

Any OpenAI-compatible server works — vLLM, llama.cpp (`http://localhost:8080/v1`), Ollama (`http://localhost:11434/v1`), LM Studio, hosted proxies (OpenRouter, Together, Groq):

```python
from crewai import LLM

llm = LLM(
    model="qwen2.5-7b-instruct",          # the server's model id — NO "openai/" prefix
    provider="openai",                     # force the native OpenAI SDK path
    base_url="http://localhost:8080/v1",
    api_key="dummy",                       # local servers ignore it
)
researcher = Agent(..., llm=llm)
```

> **Verified trap (crewai 1.15):** an `"openai/<model>"` prefix is validated against crewai's hardcoded model catalog; unknown ids fall through to the LiteLLM fallback, which raises `ImportError` unless `litellm` is installed. The explicit `provider="openai"` kwarg skips catalog validation and routes natively — verified end-to-end against a live OpenAI-compatible server by `examples/crewai-agent/`.

Ollama: `LLM(model="ollama/qwen3", base_url="http://localhost:11434")`. Disable crew `memory` unless a local embedding endpoint is configured — memory triggers embedding calls that fail offline. Small-model discipline: prompting-guide.md §5–6, §8.

## Offline smoke test (no API key)

Assert structure, not LLM output:

```python
# tests/test_smoke.py
from agent_pkg.crew import build_crew   # agent_pkg = your package name

def test_crew_wiring():
    crew = build_crew()
    assert len(crew.agents) == 2
    assert len(crew.tasks) == 2
    assert crew.tasks[1].context == [crew.tasks[0]]      # writer consumes research
    assert crew.tasks[0].agent.role.startswith("Senior")
```

With a key available, run one cheap real pass: `build_crew().kickoff(inputs={"topic": "smoke"})` on a mini model.

For a full offline `kickoff` (real sequential loop, no network), subclass `crewai.BaseLLM` (Pydantic ABC in 1.15: construct with `model=`, implement `call()` returning a ReAct-shaped `"Thought: ...\nFinal Answer: ..."` string, keep `supports_function_calling() -> False` to stay on the plain-text executor path) and pass it as each agent's `llm`. Working implementation: `examples/crewai-agent/src/crewai_agent/crew.py`. Note `step_callback` does not fire with an immediate-final-answer fake — drive progress from `task_callback`.
