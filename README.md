# skills

A collection of **Agent Skills** — packaged, model-invocable capabilities that
extend an AI agent with domain expertise, reusable workflows, and runnable
reference implementations.

Each skill is a **self-contained directory** (a `SKILL.md` entry point plus any
`references/`, `examples/`, and assets it needs) that an agent loads on demand
when a task matches its purpose. The `SKILL.md` format is portable across
compatible agent runtimes and hosts — Claude (Claude Code / the Agent SDK) is one,
and the same skills can be adapted to any agent framework that supports
tool/skill loading.

This repository is a growing library — new skills are added as separate
top-level folders, each independently versioned and usable on its own.

## Available skills

| Skill | What it does |
|-------|--------------|
| [`ai-agent-builder`](ai-agent-builder/) | Builds specialized AI agents and multi-agent systems from a plain-English description — selects the framework (LangGraph, CrewAI, Microsoft Agent Framework, Pydantic AI, OpenAI Agents SDK, or the Vercel AI SDK), then scaffolds and delivers a working agent with a TUI or non-TUI interface. Ships 7 runnable example scaffolds, 14 reference guides, and an eval harness. |

_More skills coming._

## Layout

```
skills/
├── ai-agent-builder/        # one skill = one directory
│   ├── SKILL.md             # entry point (name + description frontmatter)
│   ├── references/          # guides loaded on demand
│   └── examples/            # runnable reference implementations
└── <next-skill>/            # future skills drop in as sibling folders
```

## Using a skill

Point a compatible agent host at this repository — or copy an individual skill
folder into your agent's skills directory. The agent reads each `SKILL.md` and
invokes the skill automatically when a request matches its description. Skills
that ship code examples can also be used directly as standalone starting points,
independent of any agent.
