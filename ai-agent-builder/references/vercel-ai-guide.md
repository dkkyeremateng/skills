# Vercel AI SDK Build Guide (TypeScript)

The Vercel AI SDK (`ai`) is the most widely adopted TypeScript AI SDK: model-agnostic, a clean `streamText().fullStream` of typed parts, a built-in tool loop, and first-class testing (`MockLanguageModelV4`). This is the skill's **TypeScript track** — reach for it when the user wants a Node/TS agent, a web-app backend, or is already in the Vercel/Next.js ecosystem.

**Interface note:** the TS scaffold ships a streaming **REPL + headless CLI**, not the Python Textual TUI (a full TS terminal UI isn't worth the maintenance). For a richer UI, swap the REPL for [Ink](https://github.com/vadimdemedes/ink) or an HTTP server — the adapter is unchanged.

## Install

```jsonc
// package.json
{
  "type": "module",
  "dependencies": { "ai": "^7", "@ai-sdk/openai": "^4", "zod": "^4", "dotenv": "^17" },
  "devDependencies": { "typescript": "^5", "tsx": "^4", "vitest": "^4", "@types/node": "^22" }
}
```

Run TS directly with `tsx` in dev; compile with `tsc` for production.

## Project layout

`src/agent.ts` (model + fake), `src/adapter.ts` (stream → `AgentEvent`), `src/tools.ts`, `src/events.ts`, `src/pricing.ts`, `src/tracing.ts`, `src/sessions.ts`, `src/main.ts` (REPL + headless CLI), `test/`, `eval/`.

## Single agent

```ts
// src/agent.ts
import { createOpenAI } from "@ai-sdk/openai";
import type { LanguageModel } from "ai";

export const INSTRUCTIONS = "You are a helpful assistant. Use tools when they help; keep answers concise.";

export function buildModel(model?: string): LanguageModel {
  const name = model ?? process.env.OPENAI_MODEL ?? "gpt-4.1-mini";
  const baseURL = process.env.OPENAI_API_BASE;
  const provider = createOpenAI({
    apiKey: process.env.OPENAI_API_KEY || (baseURL ? "dummy" : ""),
    ...(baseURL ? { baseURL } : {}),
  });
  return provider(name);
}
```

The system prompt is a plain string (no `.format()` brace trap — prompting-guide.md §7). Drive a turn with `streamText` (below) or `generateText` for one-shot.

## Tools

A tool is `tool({ description, inputSchema, execute })` with a zod schema — the schema becomes the JSON schema, `description` the routing hint:

```ts
// src/tools.ts
import { tool } from "ai";
import { z } from "zod";

export const wordCount = tool({
  description: "Count the number of words in the given text.",
  inputSchema: z.object({ text: z.string() }),
  execute: async ({ text }) => text.trim().split(/\s+/).filter(Boolean).length,
});
```

Pass tools as a named record to `streamText({ tools: { wordCount } })`. Give each agent only the tools its role needs (prompting-guide.md §3).

## Streaming (for REPL/CLI wiring)

`streamText(...).fullStream` yields typed parts — map them onto the `AgentEvent` contract. `stopWhen: stepCountIs(n)` runs the tool loop (call → execute → continue):

```ts
// src/adapter.ts
import { streamText, stepCountIs } from "ai";

const result = streamText({
  model: buildModel(model),
  system: INSTRUCTIONS,
  messages,                         // ModelMessage[] — see Sessions
  tools,
  stopWhen: stepCountIs(6),
});
for await (const part of result.fullStream) {
  switch (part.type) {
    case "text-delta":      yield token(part.text); break;             // streamed answer
    case "reasoning-delta": yield reasoning(part.text); break;         // reasoning models
    case "tool-call":       yield toolStart(part.toolName, part.input, part.toolCallId); break;
    case "tool-result":     yield toolEnd(part.toolCallId, part.output); break;
    case "error":           yield error(part.error); break;
  }
}
const answer = await result.text;
const usage = await result.usage;   // .inputTokens / .outputTokens / .inputTokenDetails.cacheRead
```

## Sessions & memory

Keep the conversation as a `ModelMessage[]` per session and append the assistant answer each turn:

```ts
const messages: ModelMessage[] = [...history, { role: "user", content: userMsg }];
// ...after the turn:
history = [...messages, { role: "assistant", content: answer }];
```

For cross-session long-term memory, see memory-guide.md.

## Structured output

Ask for typed, validated output — the primary mechanism, not prompt-only formatting (prompting-guide.md §9):

```ts
import { generateObject } from "ai";
import { z } from "zod";
const { object } = await generateObject({
  model: buildModel(),
  schema: z.object({ title: z.string(), facts: z.array(z.string()) }),
  prompt: "Summarize ACME's 2025 results",
});
// or streamText({ experimental_output: Output.object({ schema }) }) for streaming + tools
```

## Multi-agent

The SDK is agent-light; compose by calling one agent from another's tool, or use the newer `ToolLoopAgent` (`Agent`) abstraction. A delegating tool:

```ts
const delegateSearch = tool({
  description: "Delegate a self-contained web-research task to the search specialist.",
  inputSchema: z.object({ task: z.string() }),
  execute: async ({ task }) => (await generateText({ model, system: SEARCH_PROMPT, prompt: task, tools: searchTools })).text,
});
```

Write the tool's `description` as routing criteria (prompting-guide.md §2).

## MCP servers

The AI SDK is an MCP client — load a server's tools and merge them in:

```ts
import { experimental_createMCPClient as createMCPClient } from "ai";
import { Experimental_StdioMCPTransport as StdioTransport } from "ai/mcp-stdio";

const mcp = await createMCPClient({
  transport: new StdioTransport({ command: "npx", args: ["-y", "@modelcontextprotocol/server-filesystem", "/workspace"] }),
});
const result = streamText({ model, tools: { ...localTools, ...(await mcp.tools()) }, ... });
// close mcp when done
```

Give each agent only the servers its role needs; gate destructive MCP tools behind approval.

## OpenAI-compatible endpoints (hosted proxies + local LLMs)

Any OpenAI-compatible server works — pass `baseURL` to `createOpenAI`:

```ts
const provider = createOpenAI({ baseURL: "http://localhost:8080/v1", apiKey: "dummy" });
const model = provider("qwen2.5-7b-instruct");
```

Honor the env contract: `OPENAI_MODEL`, `OPENAI_API_KEY`, optional `OPENAI_API_BASE` (key defaults to `"dummy"` when a base URL is set). Small-model discipline: prompting-guide.md §5–6, §8.

## Offline fake & tests (built-in)

`MockLanguageModelV4` from `ai/test` drives fully offline runs — no key, no network. Its `doStream` returns a stream of model-protocol parts via `simulateReadableStream`:

```ts
import { MockLanguageModelV4, simulateReadableStream } from "ai/test";

const fake = new MockLanguageModelV4({
  doStream: async () => ({ stream: simulateReadableStream({ chunks: [
    { type: "stream-start", warnings: [] },
    { type: "text-start", id: "t1" },
    { type: "text-delta", id: "t1", delta: "FAKE-OK ..." },
    { type: "text-end", id: "t1" },
    { type: "finish", finishReason: "stop", usage: { inputTokens: 0, outputTokens: 0 } },
  ] as never[] }) }),
});
```

For a tool-calling test, make `doStream` stateful: return a `tool-call` part on the first call, then the final `text-delta` on the second. This is how the scaffold's `--fake` mode, smoke tests, and CI stay hermetic. Type the `chunks` loosely (`as never[]`) — the model-protocol part shape shifts between SDK versions.
