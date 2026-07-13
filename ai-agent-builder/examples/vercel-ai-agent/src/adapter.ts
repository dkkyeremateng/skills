/**
 * Framework adapter: maps the Vercel AI SDK stream onto AgentEvent.
 *
 * Interfaces (REPL, headless CLI, eval) depend only on `runTurn`; swapping the
 * framework means rewriting this file and agent.ts, nothing else.
 *
 * Streaming model: `streamText(...).fullStream` yields typed parts:
 *   text-delta       -> token
 *   reasoning-delta  -> reasoning
 *   tool-call        -> tool_start   (toolCallId / toolName / input)
 *   tool-result      -> tool_end     (toolCallId / output)
 *   error            -> error
 * After the stream, `result.usage` has token counts and `result.text` the answer.
 * `stopWhen: stepCountIs(n)` runs the tool loop (call -> execute -> continue).
 *
 * Memory: the SDK is stateless; we keep the conversation as a message list per
 * session and append the assistant answer after each turn.
 *
 * Reasoning: reasoning models emit reasoning-delta parts; the offline fake does
 * not, so in `--fake` mode we inject one deterministic reasoning event up front.
 * `think=false` suppresses the trace (real or injected).
 */
import {
  generateText,
  type LanguageModel,
  type ModelMessage,
  stepCountIs,
  streamText,
} from "ai";
import { AGENT_NAME, buildModel, INSTRUCTIONS, tools } from "./agent.js";
import { type AgentEvent, ev } from "./events.js";
import { getMemory, inject } from "./memory.js";
import { contextCap } from "./pricing.js";

export interface RunOptions {
  fake?: boolean;
  model?: string;
  think?: boolean;
  /** Test seam: inject a pre-built LanguageModel (e.g. a tool-calling mock). */
  _model?: LanguageModel;
}

const histories = new Map<string, ModelMessage[]>();

// Auto-compaction (interface-agnostic): the last turn's input-token count per
// session key, used to decide whether to compact *before* the next turn.
const lastInput = new Map<string, number>();

function autoCompactFraction(): number | null {
  const raw = process.env.AGENT_AUTO_COMPACT;
  if (!raw) return null;
  const frac = Number(raw);
  return Number.isFinite(frac) && frac > 0 && frac <= 1 ? frac : null;
}

// Test-only seam: seed a session key's last input-token count so the auto-compact
// threshold can be exercised deterministically (fake mode reports 0 tokens).
export function __setLastInputForTest(
  sessionId: string,
  fake: boolean,
  model: string | undefined,
  tokens: number,
): void {
  lastInput.set(`${sessionId}|${fake}|${model ?? ""}`, tokens);
}

export function resetSession(sessionId: string): void {
  for (const key of [...histories.keys()]) {
    if (key.startsWith(`${sessionId}|`)) histories.delete(key);
  }
  for (const key of [...lastInput.keys()]) {
    if (key.startsWith(`${sessionId}|`)) lastInput.delete(key);
  }
}

const COMPACT_KEEP_LAST = 4; // recent messages left verbatim after the summary seed

// Instruction for the standalone summarizer used by /compact. It condenses the
// older turns into a compact recap that seeds the next turn in place of the full
// history, so the running context (and cost) shrinks while the thread stays
// coherent.
const SUMMARY_SYSTEM_PROMPT =
  "You compress a conversation into a compact briefing so it can continue with " +
  "less context. Preserve everything future turns need: the user's goals and " +
  "open questions, key facts and decisions, tool findings, and any conclusions " +
  "or next steps. Drop pleasantries and redundancy. Write terse notes " +
  "(bullet-style is fine), not prose, in the third person. Do not invent facts.";

function renderTranscript(messages: ModelMessage[]): string {
  return messages
    .map((m) => {
      const text = typeof m.content === "string" ? m.content : JSON.stringify(m.content);
      return `${m.role}: ${text}`;
    })
    .join("\n");
}

async function summarizeMessages(messages: ModelMessage[], model?: string): Promise<string> {
  const result = await generateText({
    model: buildModel(false, model),
    system: SUMMARY_SYSTEM_PROMPT,
    prompt: renderTranscript(messages),
  });
  return result.text;
}

/**
 * Summarize the older messages in this session and rewrite its stored history so
 * the running context (and cost) shrinks, while recent turns stay verbatim and
 * the conversation continues coherently.
 *
 * Returns `{ removed, kept, summary }`; `removed === 0` means there was too little
 * history to be worth compacting (a no-op).
 */
export async function compactSession(
  sessionId: string,
  opts: RunOptions = {},
): Promise<{ removed: number; kept: number; summary: string }> {
  const { fake = false, model } = opts;
  const key = `${sessionId}|${fake}|${model ?? ""}`;
  const msgs = histories.get(key);
  if (!msgs || msgs.length <= COMPACT_KEEP_LAST + 1) {
    return { removed: 0, kept: msgs?.length ?? 0, summary: "" };
  }
  // Advance the cut forward to the next user message so the kept tail starts on a
  // user turn, never a bare assistant/tool response.
  let cut = msgs.length - COMPACT_KEEP_LAST;
  while (cut < msgs.length && msgs[cut].role !== "user") cut++;
  const head = msgs.slice(0, cut);
  const tail = msgs.slice(cut);
  if (head.length === 0) return { removed: 0, kept: msgs.length, summary: "" };
  // Fake mode has no model to summarize with; stub the recap so /compact is
  // exercised offline (tests, --fake).
  const summary = fake
    ? `[compacted ${head.length} earlier message(s)]`
    : await summarizeMessages(head, model);
  histories.set(key, [
    { role: "user", content: `Summary of the earlier conversation:\n${summary}` },
    ...tail,
  ]);
  return { removed: head.length, kept: tail.length + 1, summary };
}

function snippet(value: unknown, limit: number): string {
  const s = typeof value === "string" ? value : JSON.stringify(value ?? "");
  return s.length <= limit ? s : `${s.slice(0, limit - 1)}…`;
}

export async function* runTurn(
  userMsg: string,
  sessionId: string,
  opts: RunOptions = {},
): AsyncGenerator<AgentEvent> {
  const { fake = false, model, think = true, _model } = opts;
  const key = `${sessionId}|${fake}|${model ?? ""}`;
  // Automatic compaction (opt-in via AGENT_AUTO_COMPACT): if the previous turn's
  // input tokens reached the configured fraction of the context window, compact
  // *before* building this turn's messages so the shrunk history is used. This
  // benefits any caller of runTurn, not just the REPL's manual /compact.
  const frac = autoCompactFraction();
  if (frac !== null) {
    const prev = lastInput.get(key) ?? 0;
    const cap = contextCap(model);
    if (prev > 0 && prev >= cap * frac) {
      const res = await compactSession(sessionId, { fake, model });
      if (res.removed > 0) {
        lastInput.set(key, 0);
        yield ev(
          "status",
          `auto-compacted ${res.removed} older message(s) — context was ~${Math.round((prev / cap) * 100)}% of the window`,
        );
      }
    }
  }
  // Long-term memory (opt-in via MEMORY_BACKEND): recall + inject, remember after.
  const mem = getMemory();
  const recalled = mem ? mem.recall(userMsg) : [];
  const messages: ModelMessage[] = [
    ...(histories.get(key) ?? []),
    { role: "user", content: inject(recalled, userMsg) },
  ];
  const pending = new Map<string, [string, number]>(); // callId -> [tool, startMs]
  const parts: string[] = [];
  let tokensIn = 0;
  let tokensOut = 0;
  let tokensCache = 0;
  try {
    if (fake && think) {
      yield ev("reasoning", "Assessing the request before answering.", { agent: AGENT_NAME });
    }
    if (recalled.length > 0) {
      yield ev("status", `recalled ${recalled.length} memory item(s)`);
    }
    const result = streamText({
      model: _model ?? buildModel(fake, model),
      system: INSTRUCTIONS,
      messages,
      tools,
      stopWhen: stepCountIs(6),
    });
    for await (const part of result.fullStream) {
      switch (part.type) {
        case "text-delta":
          if (part.text) {
            parts.push(part.text);
            yield ev("token", part.text);
          }
          break;
        case "reasoning-delta":
          if (think && part.text) yield ev("reasoning", part.text, { agent: AGENT_NAME });
          break;
        case "tool-call": {
          pending.set(part.toolCallId, [part.toolName, Date.now()]);
          yield ev("tool_start", `${AGENT_NAME} · ${part.toolName} …`, {
            agent: AGENT_NAME,
            tool: part.toolName,
            detail: snippet(part.input, 400),
            callId: part.toolCallId,
          });
          break;
        }
        case "tool-result": {
          const [name, started] = pending.get(part.toolCallId) ?? [part.toolName, Date.now()];
          pending.delete(part.toolCallId);
          const durationMs = Date.now() - started;
          yield ev("tool_end", `${AGENT_NAME} · ${name} ✓ (${(durationMs / 1000).toFixed(1)}s)`, {
            agent: AGENT_NAME,
            tool: name,
            detail: snippet(part.output, 600),
            durationMs,
            ok: true,
            callId: part.toolCallId,
          });
          break;
        }
        case "error":
          yield ev("error", String(part.error));
          return;
      }
    }
    const answer = parts.join("") || (await result.text);
    if (!fake) {
      const u = (await result.usage) as {
        inputTokens?: number;
        outputTokens?: number;
        cachedInputTokens?: number;
        inputTokenDetails?: { cacheRead?: number; cacheReadTokens?: number };
      };
      tokensIn = u.inputTokens ?? 0;
      tokensOut = u.outputTokens ?? 0;
      tokensCache =
        u.cachedInputTokens ?? u.inputTokenDetails?.cacheRead ?? u.inputTokenDetails?.cacheReadTokens ?? 0;
    }
    histories.set(key, [...messages, { role: "assistant", content: answer }]);
    lastInput.set(key, tokensIn); // feed the next turn's auto-compact decision
    if (mem) mem.remember(userMsg, answer); // persist the exchange
    // Exactly one usage event per turn (all-zero in fake mode), before final.
    yield ev("usage", "", { tokensIn, tokensOut, tokensCache });
    yield ev("final", answer);
  } catch (e) {
    yield ev("error", e instanceof Error ? e.message : String(e));
  }
}
