# AI Agent Builder

An ai-agent skill that scaffolds, implements, and delivers **production-quality AI
agents and multi-agent systems** — you describe the agent you want, and the
skill picks the right framework, generates a complete tested project, and tells
you how to run it.

It builds on **five Python frameworks** — LangGraph, CrewAI, Microsoft Agent
Framework, Pydantic AI, and the OpenAI Agents SDK — or on the **Vercel AI SDK**
(a TypeScript track). Each is delivered as a runnable app with a terminal UI, a
CLI, an HTTP API, or an importable library — your choice.

## What you get

Every agent this skill produces is a complete project copied from a battle-tested
scaffold, not generated from scratch. Out of the box it includes:

- **A streaming interface** — a Textual terminal chat UI (Python), a streaming
  REPL (TypeScript), or a CLI / HTTP API / library if you ask for one.
- **A headless mode** — `--prompt "..."` for one-shot runs and scripting.
- **An offline fake mode** — `--fake` runs deterministically with no API key, so
  tests and demos never need credentials.
- **Offline smoke tests** — `pytest` / `vitest`, green without a network.
- **An eval harness** — four scorers (contains, regex, trajectory, LLM-judge), a
  dataset file, and a CI gate you can wire into GitHub Actions.
- **Observability** — an env-gated OpenTelemetry layer (Langfuse / LangSmith /
  Phoenix / any OTLP backend) plus live token & cost tracking.
- **Opt-in long-term memory** — a `MEMORY_BACKEND`-gated module (off by default)
  with a zero-dependency local backend that recalls facts across sessions.
- **Local & self-hosted model support** — point `OPENAI_API_BASE` at Ollama,
  llama.cpp, LM Studio, vLLM, or any OpenAI-compatible proxy.
- **Runtime sign-in** — a `/login` command (and `--login` on the CLI) backed by a
  `0600` credential store, so switching provider or model needs no `.env` edit and
  no restart. The store outranks `OPENAI_*`, which stay as the fallback.
- **A Dockerfile** for containerized deployment.

## How to use it

Just describe the agent in plain language. The skill activates on requests to
create, build, scaffold, or generate an AI agent, agent team, crew, agentic
workflow, or terminal agent app. For example:

- "Build me a research agent with web search and a terminal chat UI."
- "Create a crew of a researcher, a writer, and an editor that produces a report."
- "Scaffold a TypeScript agent for my Next.js backend that answers support tickets."
- "I need a stateful agent with human approval gates and resumable runs."
- "Make an OpenAI Agents SDK agent with input/output guardrails."

The skill will:

1. **Extract requirements** — topology, control flow, tools, memory, interface,
   deployment, and model target.
2. **Choose a framework** and tell you which one and why before building. (You can
   always name the framework yourself and it will honor that.)
3. **Choose an interface** — TUI, REPL, CLI, API, or library.
4. **Scaffold and implement** — copy the matching example, then customize the
   agent definition, tools, and prompts.
5. **Verify** — run the offline tests and a `--fake` turn, and report what was
   checked and how to run the agent (both cloud and local config).

### How the framework gets picked

| You want… | Framework |
|---|---|
| TypeScript / Node / Next.js / a web-app backend | **Vercel AI SDK** |
| A Microsoft/.NET-aligned or Semantic-Kernel agent | **Microsoft Agent Framework** |
| A role-based team or task pipeline, fast to build | **CrewAI** |
| Typed/validated output, type-safety, a simple tool-using agent | **Pydantic AI** |
| An OpenAI-native agent, handoff delegation, or guardrails-first | **OpenAI Agents SDK** |
| Custom control flow, durable/resumable runs, human-in-the-loop, LangChain | **LangGraph** |

Name a framework explicitly and it always wins.

## Running a delivered agent

Each generated project ships its own `README.md` with exact commands. Typically:

**Python**
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env          # add OPENAI_API_KEY, or point OPENAI_API_BASE at a local server
python -m <package>.main             # launch the TUI
python -m <package>.main --prompt "hello"   # one-shot
python -m <package>.main --fake --prompt "hi"   # offline, no key
pytest -q                     # offline smoke tests
```

**TypeScript** (Vercel AI SDK)
```bash
npm install
cp .env.example .env
npm run dev                   # streaming REPL
node dist/main.js --fake --prompt "hi"   # offline, no key
npm test                      # vitest
```

## Repository layout

```
ai-agent-builder/
├── SKILL.md                     # the skill's instructions (read by ai-agent, not you)
├── README.md                    # this file
├── references/                  # build guides ai-agent reads on demand
│   ├── <framework>-guide.md     # one per framework (langgraph, crewai, …, vercel-ai)
│   ├── interface-guide.md       # TUI / REPL / CLI / API / library patterns
│   ├── prompting-guide.md       # single- and multi-agent prompt design
│   ├── evaluation-guide.md      # eval harness, scorers, CI gate
│   ├── observability-guide.md   # tracing / token & cost tracking
│   ├── memory-guide.md          # session vs long-term memory
│   ├── structured-store-guide.md # queryable records (ingest → filter by field)
│   ├── auth-login-guide.md      # credential store + /login (ships; OAuth is opt-in)
│   ├── deployment-guide.md      # containerization & hosting
│   └── checklist.md             # pre/post-code verification
└── examples/                    # complete, tested scaffolds (the starting points)
    ├── langgraph-agent/               # Python, single agent
    ├── crewai-agent/                  # Python, role-based crew
    ├── agent-framework-agent/         # Python, Microsoft Agent Framework
    ├── pydantic-ai-agent/             # Python, Pydantic AI
    ├── openai-agents-agent/           # Python, OpenAI Agents SDK
    ├── langgraph-supervisor-agent/    # Python, worked multi-agent (supervisor → researcher + writer)
    └── vercel-ai-agent/               # TypeScript, Vercel AI SDK
```

The `examples/` scaffolds are runnable on their own — copy any one and explore
it directly if you'd rather start by hand than through the skill.

## Notes

- **API keys stay in the environment.** Every scaffold loads config from `.env`
  and ships a `.env.example`; nothing is hardcoded. `--fake` needs no key at all. `/login`
  moves credentials into a `0600` file under your home directory that is never
  exported to child processes; the environment stays as the fallback. Stored
  secrets are masked in everything the agent prints, so a provider that echoes
  your key back in a 401 doesn't leak it into the transcript or a CI log.
- **Security defaults are conservative.** Shell/code-execution and destructive
  tools are omitted unless you explicitly ask, and are sandboxed or gated behind
  human approval when you do.
