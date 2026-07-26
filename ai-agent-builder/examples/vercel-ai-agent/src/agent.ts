/**
 * Agent construction (Vercel AI SDK).
 *
 * `buildModel` returns a LanguageModel in one of two modes:
 *   - real — an OpenAI (or OpenAI-compatible) model via `createOpenAI`, honoring
 *     the OPENAI_* env contract.
 *   - fake — a `MockLanguageModelV4` that streams a deterministic reply fully
 *     offline (no key), so the smoke tests and `--fake` path are hermetic.
 *
 * The demo tools live in tools.ts; the model + tools are combined in adapter.ts
 * via `streamText`.
 */
import { createOpenAI } from "@ai-sdk/openai";
import type { LanguageModel } from "ai";
import { MockLanguageModelV4, simulateReadableStream } from "ai/test";
import { currentDate, wordCount } from "./tools.js";

export const AGENT_NAME = "assistant";
export const INSTRUCTIONS =
  "You are a helpful assistant. Use the available tools when they help answer " +
  "the question; otherwise answer directly. Keep answers concise.";
export const FAKE_REPLY = "FAKE-OK: canned reply from the offline fake model.";

export const tools = { wordCount, currentDate };

function fakeModel(): LanguageModel {
  // `chunks` are the low-level model-protocol parts; typed loosely because the
  // SDK's exact stream-part shape shifts between versions and this is a mock.
  const chunks: unknown[] = [
    { type: "stream-start", warnings: [] },
    { type: "text-start", id: "t1" },
    { type: "text-delta", id: "t1", delta: FAKE_REPLY },
    { type: "text-end", id: "t1" },
    { type: "finish", finishReason: "stop", usage: { inputTokens: 0, outputTokens: 0, totalTokens: 0 } },
  ];
  return new MockLanguageModelV4({
    doStream: async () => ({ stream: simulateReadableStream({ chunks: chunks as never[] }) }),
  });
}

export function buildModel(fake = false, model?: string): LanguageModel {
  if (fake) return fakeModel();
  const name = model || process.env.OPENAI_MODEL || "gpt-4.1-mini";
  const baseURL = process.env.OPENAI_API_BASE;
  const provider = createOpenAI({
    // Leave it undefined when unset (not ""): the SDK then raises its own
    // "missing API key" error instead of the provider returning a bare 401.
    apiKey: process.env.OPENAI_API_KEY || (baseURL ? "dummy" : undefined),
    ...(baseURL ? { baseURL } : {}),
  });
  return provider(name);
}

export function modelName(fake: boolean, model?: string): string {
  return fake ? "offline-fake" : model || process.env.OPENAI_MODEL || "gpt-4.1-mini";
}
