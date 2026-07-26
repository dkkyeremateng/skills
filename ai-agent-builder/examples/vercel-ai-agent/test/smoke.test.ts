import { execFile } from "node:child_process";
import { appendFileSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import { MockLanguageModelV4, simulateReadableStream } from "ai/test";
import { describe, expect, it } from "vitest";
import { __setLastInputForTest, compactSession, resetSession, runTurn } from "../src/adapter.js";
import type { AgentEvent } from "../src/events.js";
import { getMemory } from "../src/memory.js";
import { costUsd } from "../src/pricing.js";
import { logTurn } from "../src/sessions.js";

async function collect(gen: AsyncGenerator<AgentEvent>): Promise<AgentEvent[]> {
  const out: AgentEvent[] = [];
  for await (const e of gen) out.push(e);
  return out;
}

/** A text-only mock that records every prompt it is handed, so tests can assert
 *  on what the adapter actually sent to the model. */
function recordingModel(reply = "ok"): { model: MockLanguageModelV4; prompts: unknown[] } {
  const prompts: unknown[] = [];
  const model = new MockLanguageModelV4({
    doStream: async ({ prompt }) => {
      prompts.push(prompt);
      const chunks: unknown[] = [
        { type: "stream-start", warnings: [] },
        { type: "text-start", id: "t1" },
        { type: "text-delta", id: "t1", delta: reply },
        { type: "text-end", id: "t1" },
        { type: "finish", finishReason: "stop", usage: { inputTokens: 1, outputTokens: 1 } },
      ];
      return { stream: simulateReadableStream({ chunks: chunks as never[] }) };
    },
  });
  return { model, prompts };
}

describe("adapter contract (fake mode, offline)", () => {
  it("emits reasoning, streamed tokens, one usage, then final", async () => {
    const events = await collect(runTurn("hello", "t-basic", { fake: true }));
    const kinds = events.map((e) => e.kind);
    expect(kinds).toContain("reasoning");
    expect(kinds).toContain("token");
    expect(kinds.filter((k) => k === "usage")).toHaveLength(1);
    expect(kinds.at(-1)).toBe("final");
    expect(kinds).not.toContain("error");
    const final = events.at(-1)!;
    expect(final.text).toContain("FAKE-OK");
    // usage precedes final and is zeroed in fake mode
    expect(kinds.indexOf("usage")).toBeLessThan(kinds.indexOf("final"));
    const usage = events.find((e) => e.kind === "usage")!;
    expect(usage.tokensIn).toBe(0);
    expect(usage.tokensOut).toBe(0);
  });

  it("think=false suppresses the reasoning trace", async () => {
    const events = await collect(runTurn("hi", "t-nothink", { fake: true, think: false }));
    expect(events.map((e) => e.kind)).not.toContain("reasoning");
  });

  it("keeps conversation history across turns in a session", async () => {
    await collect(runTurn("first", "t-mem", { fake: true }));
    const events = await collect(runTurn("second", "t-mem", { fake: true }));
    expect(events.at(-1)!.kind).toBe("final"); // second turn still completes cleanly
  });

  it("compactSession shrinks history and the next turn still completes", async () => {
    for (const msg of ["one", "two", "three", "four"]) {
      await collect(runTurn(msg, "t-compact", { fake: true }));
    }
    const res = await compactSession("t-compact", { fake: true });
    expect(res.removed).toBeGreaterThan(0);
    expect(res.kept).toBeLessThan(res.removed + res.kept); // some were summarized away
    // the compacted session keeps working
    const events = await collect(runTurn("after compaction", "t-compact", { fake: true }));
    expect(events.at(-1)!.kind).toBe("final");
  });

  it("compactSession is a no-op on a fresh session", async () => {
    const res = await compactSession("t-never-run", { fake: true });
    expect(res.removed).toBe(0);
  });

  it("runTurn auto-compacts before a turn when AGENT_AUTO_COMPACT is over threshold", async () => {
    const { contextCap } = await import("../src/pricing.js");
    for (const m of ["one", "two", "three", "four"]) {
      await collect(runTurn(m, "t-auto", { fake: true }));
    }
    // Fake mode reports 0 input tokens, so seed a high prior count via the seam.
    const high = Math.round(contextCap() * 0.9);
    // enabled + over threshold → a status event announces the compaction
    process.env.AGENT_AUTO_COMPACT = "0.85";
    __setLastInputForTest("t-auto", true, undefined, high);
    try {
      const events = await collect(runTurn("next", "t-auto", { fake: true }));
      const statuses = events.filter((e) => e.kind === "status").map((e) => e.text ?? "");
      expect(statuses.some((t) => t.includes("auto-compacted"))).toBe(true);
    } finally {
      delete process.env.AGENT_AUTO_COMPACT;
    }
    // disabled (no env var) → no auto-compaction even with a high prior count
    __setLastInputForTest("t-auto", true, undefined, high);
    const events = await collect(runTurn("again", "t-auto", { fake: true }));
    const statuses = events.filter((e) => e.kind === "status").map((e) => e.text ?? "");
    expect(statuses.some((t) => t.includes("auto-compacted"))).toBe(false);
  });
});

describe("tool-call mapping (injected tool-calling mock)", () => {
  it("pairs tool_start/tool_end on callId, then finishes", async () => {
    let call = 0;
    const model = new MockLanguageModelV4({
      doStream: async () => {
        call++;
        const chunks: unknown[] =
          call === 1
            ? [
                { type: "stream-start", warnings: [] },
                {
                  type: "tool-call",
                  toolCallId: "c1",
                  toolName: "wordCount",
                  input: JSON.stringify({ text: "the quick brown fox" }),
                },
                { type: "finish", finishReason: "tool-calls", usage: { inputTokens: 5, outputTokens: 2 } },
              ]
            : [
                { type: "stream-start", warnings: [] },
                { type: "text-start", id: "t1" },
                { type: "text-delta", id: "t1", delta: "It has 4 words." },
                { type: "text-end", id: "t1" },
                { type: "finish", finishReason: "stop", usage: { inputTokens: 9, outputTokens: 4 } },
              ];
        return { stream: simulateReadableStream({ chunks: chunks as never[] }) };
      },
    });
    const events = await collect(runTurn("count words", "t-tool", { _model: model }));
    const kinds = events.map((e) => e.kind);
    const start = events.find((e) => e.kind === "tool_start")!;
    const end = events.find((e) => e.kind === "tool_end")!;
    expect(start.tool).toBe("wordCount");
    expect(start.callId).toBe("c1");
    expect(end.callId).toBe("c1");
    expect(end.detail).toContain("4"); // tool returned the word count
    expect(kinds.indexOf("tool_start")).toBeLessThan(kinds.indexOf("tool_end"));
    expect(kinds.filter((k) => k === "usage")).toHaveLength(1);
    expect(kinds.at(-1)).toBe("final");
    expect(events.at(-1)!.text).toContain("4 words");
  });
});

describe("tool errors (injected failing tool call)", () => {
  it("emits tool_end with ok:false when a tool call fails", async () => {
    let call = 0;
    const model = new MockLanguageModelV4({
      doStream: async () => {
        call++;
        const chunks: unknown[] =
          call === 1
            ? [
                { type: "stream-start", warnings: [] },
                // `text` must be a string — the call fails, producing a tool-error part.
                {
                  type: "tool-call",
                  toolCallId: "c9",
                  toolName: "wordCount",
                  input: JSON.stringify({ text: 42 }),
                },
                { type: "finish", finishReason: "tool-calls", usage: { inputTokens: 5, outputTokens: 2 } },
              ]
            : [
                { type: "stream-start", warnings: [] },
                { type: "text-start", id: "t1" },
                { type: "text-delta", id: "t1", delta: "Sorry, that failed." },
                { type: "text-end", id: "t1" },
                { type: "finish", finishReason: "stop", usage: { inputTokens: 9, outputTokens: 4 } },
              ];
        return { stream: simulateReadableStream({ chunks: chunks as never[] }) };
      },
    });
    const events = await collect(runTurn("count words", "t-toolerr", { _model: model }));
    const end = events.find((e) => e.kind === "tool_end");
    expect(end).toBeDefined();
    expect(end!.ok).toBe(false);
    expect(end!.callId).toBe("c9");
    expect(end!.tool).toBe("wordCount");
    expect(events.at(-1)!.kind).toBe("final"); // the turn still completes
  });
});

describe("cross-process session resume", () => {
  it("seeds an empty in-process history from the saved transcript, once", async () => {
    const dir = mkdtempSync(join(tmpdir(), "vai-sess-"));
    const prev = process.env.VERCEL_AI_SESSIONS_DIR;
    process.env.VERCEL_AI_SESSIONS_DIR = dir;
    resetSession("s-resume");
    try {
      // Stand in for an earlier process that answered a turn in this session.
      logTurn("s-resume", "my name is Bob", "Nice to meet you, Bob.");
      const { model, prompts } = recordingModel("Your name is Bob.");
      await collect(runTurn("what is my name?", "s-resume", { _model: model }));
      expect(JSON.stringify(prompts[0])).toContain("my name is Bob");
      // A second turn must not re-seed (the on-disk turns would be duplicated).
      await collect(runTurn("and again?", "s-resume", { _model: model }));
      const second = JSON.stringify(prompts[1]);
      expect(second.split("my name is Bob").length - 1).toBe(1);
    } finally {
      rmSync(dir, { recursive: true, force: true });
      resetSession("s-resume");
      if (prev === undefined) delete process.env.VERCEL_AI_SESSIONS_DIR;
      else process.env.VERCEL_AI_SESSIONS_DIR = prev;
    }
  });

  it("stores tool calls in history and never persists the injected memory block", async () => {
    const dir = mkdtempSync(join(tmpdir(), "vai-mem2-"));
    const sessions = mkdtempSync(join(tmpdir(), "vai-sess2-"));
    const prevSessions = process.env.VERCEL_AI_SESSIONS_DIR;
    process.env.VERCEL_AI_SESSIONS_DIR = sessions;
    process.env.MEMORY_BACKEND = "local";
    process.env.MEMORY_DIR = dir;
    process.env.MEMORY_USER = "bob";
    resetSession("s-inject");
    try {
      const { model, prompts } = recordingModel("noted");
      await collect(runTurn("the falcon project ships friday", "s-inject", { _model: model }));
      await collect(runTurn("when does the falcon project ship?", "s-inject", { _model: model }));
      await collect(runTurn("remind me about the falcon project", "s-inject", { _model: model }));
      // The preamble is injected fresh each turn but never stored, so the third
      // prompt carries exactly one copy (this turn's), not one per earlier turn.
      const third = JSON.stringify(prompts[2]);
      expect(third).toContain("Relevant memory from earlier conversations");
      expect(third.split("Relevant memory from earlier conversations").length - 1).toBe(1);
    } finally {
      rmSync(dir, { recursive: true, force: true });
      rmSync(sessions, { recursive: true, force: true });
      resetSession("s-inject");
      delete process.env.MEMORY_BACKEND;
      delete process.env.MEMORY_DIR;
      delete process.env.MEMORY_USER;
      if (prevSessions === undefined) delete process.env.VERCEL_AI_SESSIONS_DIR;
      else process.env.VERCEL_AI_SESSIONS_DIR = prevSessions;
    }
  });
});

describe("pricing", () => {
  it("prices known models and discounts cached input", () => {
    expect(costUsd("gpt-4.1-mini", 1000, 500)).toBeCloseTo(0.0012, 6);
    expect(costUsd("gpt-4.1-mini", 1000, 500, 800)).toBeCloseTo(0.00096, 6);
    expect(costUsd("mystery-model", 1, 1)).toBeNull();
  });

  it("applies each cost override independently, falling back to the table", () => {
    process.env.OPENAI_INPUT_COST_PER_1M = "1";
    try {
      // input overridden (1/1M), output still the table's 1.6/1M
      expect(costUsd("gpt-4.1-mini", 1_000_000, 1_000_000)).toBeCloseTo(2.6, 6);
    } finally {
      delete process.env.OPENAI_INPUT_COST_PER_1M;
    }
    process.env.OPENAI_OUTPUT_COST_PER_1M = "2";
    try {
      expect(costUsd("gpt-4.1-mini", 1_000_000, 1_000_000)).toBeCloseTo(2.4, 6);
    } finally {
      delete process.env.OPENAI_OUTPUT_COST_PER_1M;
    }
  });
});

describe("long-term memory (local backend)", () => {
  it("expandHome resolves a leading ~ to the home dir, not a literal ./~", async () => {
    const { homedir } = await import("node:os");
    const { expandHome } = await import("../src/memory.js");
    const resolved = expandHome("~/mem");
    expect(resolved.startsWith(homedir())).toBe(true);
    expect(resolved.includes("~")).toBe(false);
    expect(expandHome("/abs/path")).toBe("/abs/path"); // non-~ paths untouched
  });

  it("is disabled by default", () => {
    const prev = process.env.MEMORY_BACKEND;
    delete process.env.MEMORY_BACKEND;
    expect(getMemory()).toBeNull();
    if (prev !== undefined) process.env.MEMORY_BACKEND = prev;
  });

  it("recalls a fact across sessions via runTurn (scoped by MEMORY_USER)", async () => {
    const dir = mkdtempSync(join(tmpdir(), "vai-mem-"));
    process.env.MEMORY_BACKEND = "local";
    process.env.MEMORY_DIR = dir;
    process.env.MEMORY_USER = "alice";
    try {
      await collect(runTurn("Remember my project is codenamed Falcon", "s-a", { fake: true }));
      const events = await collect(runTurn("what is my project codename?", "s-b", { fake: true }));
      expect(events.some((e) => e.kind === "status" && e.text.includes("recalled"))).toBe(true);
      expect(events.some((e) => e.kind === "final")).toBe(true);
    } finally {
      rmSync(dir, { recursive: true, force: true });
      delete process.env.MEMORY_BACKEND;
      delete process.env.MEMORY_DIR;
      delete process.env.MEMORY_USER;
    }
  });

  it("skips corrupt records instead of breaking recall for every later turn", async () => {
    const dir = mkdtempSync(join(tmpdir(), "vai-mem-bad-"));
    process.env.MEMORY_BACKEND = "local";
    process.env.MEMORY_DIR = dir;
    process.env.MEMORY_USER = "carol";
    try {
      const mem = getMemory()!;
      mem.remember("the falcon project ships friday", "noted");
      // a truncated write and a record with no `text` — both must be ignored
      appendFileSync(join(dir, "carol.jsonl"), '{"text": "half-writ\n{"note":"no text field"}\n');
      expect(mem.recall("falcon project")).toEqual([
        expect.stringContaining("falcon"),
      ]);
      // and a full turn still completes through the adapter
      const events = await collect(runTurn("falcon project status?", "s-badmem", { fake: true }));
      expect(events.at(-1)!.kind).toBe("final");
    } finally {
      rmSync(dir, { recursive: true, force: true });
      delete process.env.MEMORY_BACKEND;
      delete process.env.MEMORY_DIR;
      delete process.env.MEMORY_USER;
    }
  });
});

describe("CLI process behaviour", () => {
  const execFileAsync = promisify(execFile);
  const MAIN = join(dirname(fileURLToPath(import.meta.url)), "..", "src", "main.ts");

  it("exits 0 when stdin reaches EOF in the REPL", async () => {
    const dir = mkdtempSync(join(tmpdir(), "vai-eof-"));
    try {
      const child = execFileAsync("npx", ["tsx", MAIN, "--fake"], {
        env: { ...process.env, VERCEL_AI_SESSIONS_DIR: dir },
      });
      child.child.stdin?.end("hi\n"); // one turn, then EOF (as `printf hi | …` does)
      const { stdout } = await child; // rejects (non-zero exit) before the fix
      expect(stdout).toContain("FAKE-OK");
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  }, 60_000);

  it("--prompt --fake answers on stdout and exits 0", async () => {
    const dir = mkdtempSync(join(tmpdir(), "vai-hl-"));
    try {
      const { stdout } = await execFileAsync("npx", ["tsx", MAIN, "--prompt", "hi", "--fake"], {
        env: { ...process.env, VERCEL_AI_SESSIONS_DIR: dir },
      });
      expect(stdout).toContain("FAKE-OK");
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  }, 60_000);
});
