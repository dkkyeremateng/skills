import { execFile } from "node:child_process";
import { appendFileSync, existsSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import { MockLanguageModelV4, simulateReadableStream } from "ai/test";
import { beforeEach, describe, expect, it } from "vitest";
import { __setLastInputForTest, compactSession, resetSession, runTurn } from "../src/adapter.js";
import * as auth from "../src/auth.js";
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

// --- credential store --------------------------------------------------------

describe("auth store", () => {
  const dir = mkdtempSync(join(tmpdir(), "auth-"));

  beforeEach(() => {
    process.env.VERCEL_AI_AUTH_FILE = join(dir, `${Math.random()}.json`);
    delete process.env.OPENAI_API_BASE;
    delete process.env.OPENAI_API_KEY;
    delete process.env.OPENAI_MODEL;
  });

  it("redacts a secret reached through $VAR", () => {
    // $VAR indirection is the recommended pattern, so it must not be the one
    // redaction misses — masking only literals would leave the safer
    // configuration with the weaker leak protection.
    process.env.PROVIDER_TOKEN = "sk-live-INDIRECT-9999";
    auth.setCredential("acme", { base_url: "https://acme.test/v1", key: "$PROVIDER_TOKEN" });
    const leaked = "401 unauthorized: key sk-live-INDIRECT-9999 rejected";
    expect(auth.redact(leaked)).not.toContain("sk-live-INDIRECT-9999");
    delete process.env.PROVIDER_TOKEN;
  });

  it("displayModel never expands the key", () => {
    // A repaint path must not run a secret helper.
    process.env.VERCEL_AI_AUTH_ALLOW_EXEC = "1";
    const marker = join(dir, `ran-${Math.random()}`);
    auth.setCredential("vault", { model: "acme-1", key: `!touch ${marker}; echo sk-x` });
    for (let i = 0; i < 10; i++) expect(auth.displayModel()).toBe("acme-1");
    expect(existsSync(marker)).toBe(false);
    delete process.env.VERCEL_AI_AUTH_ALLOW_EXEC;
  });

  it("displayEndpoint agrees with resolve and never expands the key", () => {
    // Reading OPENAI_API_BASE directly would name api.openai.com while the turn
    // goes to the credential's gateway — the endpoint it never reaches.
    process.env.VERCEL_AI_AUTH_ALLOW_EXEC = "1";
    process.env.OPENAI_API_BASE = "https://api.openai.com/v1";
    const marker = join(dir, `ran-${Math.random()}`);
    auth.setCredential("gw", { base_url: "https://gw.test/v1", key: `!touch ${marker}; echo sk-x` });
    for (let i = 0; i < 10; i++) expect(auth.displayEndpoint()).toBe("https://gw.test/v1");
    expect(existsSync(marker)).toBe(false);
    expect(auth.displayEndpoint()).toBe(auth.resolve().baseURL);
    expect(auth.endpointLabel()).not.toContain("api.openai.com");

    auth.deactivate();
    expect(auth.displayEndpoint()).toBe("https://api.openai.com/v1");
    delete process.env.OPENAI_API_BASE;
    expect(auth.displayEndpoint()).toBe(auth.DEFAULT_ENDPOINT);
    delete process.env.VERCEL_AI_AUTH_ALLOW_EXEC;
  });

  it("reads an empty store as nothing configured", () => {
    expect(auth.providers()).toEqual([]);
    expect(auth.active()).toBe("");
  });

  it("writes the credential file 0600", () => {
    auth.setCredential("p", { type: "api_key", key: "sk-abcdefghij" });
    expect(statSync(auth.authFile()).mode & 0o777).toBe(0o600);
  });

  it("resolves explicit arg, then store, then env", () => {
    process.env.OPENAI_API_BASE = "https://env/v1";
    process.env.OPENAI_API_KEY = "sk-ENV";
    process.env.OPENAI_MODEL = "env-model";
    expect(auth.resolve()).toEqual({ model: "env-model", baseURL: "https://env/v1", apiKey: "sk-ENV" });

    auth.setCredential("p", { key: "sk-STORED", base_url: "https://stored/v1", model: "stored-model" });
    expect(auth.resolve()).toEqual({ model: "stored-model", baseURL: "https://stored/v1", apiKey: "sk-STORED" });
    expect(auth.resolve("explicit").model).toBe("explicit");
  });

  it("never pairs a stored credential with a foreign env key", () => {
    process.env.OPENAI_API_BASE = "https://env/v1";
    process.env.OPENAI_API_KEY = "sk-ENV";
    auth.setCredential("p", { key: "sk-STORED" });          // no base_url
    const r = auth.resolve();
    expect(r.baseURL).toBeUndefined();
    expect(r.apiKey).toBe("sk-STORED");
  });

  it("keeps the dummy-key contract on the env path", () => {
    process.env.OPENAI_API_BASE = "http://localhost:11434/v1";
    expect(auth.resolve().apiKey).toBe("dummy");
  });

  it("logout keeps the credential, delete removes it", () => {
    auth.setCredential("p", { key: "sk-abcdefghij" });
    expect(auth.deactivate()).toBe(true);
    expect(auth.active()).toBe("");
    expect(auth.providers()).toEqual(["p"]);
    expect(auth.activate("p")).toBe(true);
    expect(auth.forget("p")).toBe(true);
    expect(auth.providers()).toEqual([]);
  });

  it("degrades to env when the store is corrupt", () => {
    auth.setCredential("p", { key: "sk-abcdefghij" });
    writeFileSync(auth.authFile(), "{ not json");
    process.env.OPENAI_API_KEY = "sk-ENV";
    expect(auth.load().providers).toEqual({});
    expect(auth.resolve().apiKey).toBe("sk-ENV");
  });

  it("redacts a stored key out of an error string", () => {
    auth.setCredential("p", { key: "sk-supersecret-value" });
    const out = auth.redact("AuthenticationError: bad key sk-supersecret-value");
    expect(out).not.toContain("sk-supersecret-value");
    expect(out).toContain("sk-s");
  });

  it("keeps command indirection off unless opted in", () => {
    delete process.env[auth.EXEC_ENV_VAR];
    expect(auth.resolveValue("!echo leaked")).toBe("");
    process.env[auth.EXEC_ENV_VAR] = "1";
    expect(auth.resolveValue("!echo allowed")).toBe("allowed");
    delete process.env[auth.EXEC_ENV_VAR];
  });

  it("keeps the secret out of the file with $VAR indirection", () => {
    process.env.MY_PROVIDER_KEY = "sk-from-env";
    auth.setCredential("p", { key: "$MY_PROVIDER_KEY" });
    expect(readFileSync(auth.authFile(), "utf8")).not.toContain("sk-from-env");
    expect(auth.resolve().apiKey).toBe("sk-from-env");
  });

  it("never lets an unresolved stored key borrow the env key", () => {
    // Returning undefined here would make createOpenAI read OPENAI_API_KEY
    // itself and pair it with the *stored* endpoint — the wrong-provider 401
    // the pairing invariant exists to prevent.
    process.env.OPENAI_API_KEY = "sk-ENV";
    delete process.env.MY_MISSING_KEY;
    auth.setCredential("anthropic", { key: "$MY_MISSING_KEY", base_url: "https://api.anthropic.com/v1" });

    const r = auth.resolve();
    expect(r.baseURL).toBe("https://api.anthropic.com/v1");
    expect(r.apiKey).not.toBe("sk-ENV");
    expect(r.apiKey).toBe(auth.PLACEHOLDER_KEY);
    expect(auth.keyUnresolved()).toBe(true);
    expect(auth.endpointLabel()).toContain("key unresolved");
  });

  it("counts a blocked !command helper as unresolved", () => {
    process.env.OPENAI_API_KEY = "sk-ENV";
    delete process.env[auth.EXEC_ENV_VAR];
    auth.setCredential("p", { key: "!echo sk-secret" });
    expect(auth.resolve().apiKey).toBe(auth.PLACEHOLDER_KEY);
    expect(auth.keyUnresolved()).toBe(true);
  });

  it("does not flag a key that resolves", () => {
    auth.setCredential("p", { key: "sk-abcdefghij" });
    expect(auth.keyUnresolved()).toBe(false);
    expect(auth.endpointLabel()).not.toContain("key unresolved");
  });

  it("never serves a stale store from the cache", () => {
    // Back-to-back writes land inside a single mtime tick on a coarse clock.
    for (let i = 0; i < 5; i++) {
      auth.setCredential(`p${i}`, { key: `sk-${i}bcdefghij` });
      expect(auth.active()).toBe(`p${i}`);
      expect(auth.resolve().apiKey).toBe(`sk-${i}bcdefghij`);
    }
    auth.forget("p4");
    expect(auth.providers()).not.toContain("p4");
  });

  it("hands back a copy so a caller cannot poison the cache", () => {
    auth.setCredential("p", { key: "sk-abcdefghij" });
    const data = auth.load();
    data.providers.injected = { key: "sk-nope" };
    expect(auth.providers()).toEqual(["p"]);
  });

  it("has no lazy require() — this package is ESM", () => {
    // Asserted on the source, not by calling it: `require` is undefined in real
    // ESM, but BOTH the vitest transform and tsx inject a shim, so every
    // in-process test of a lazy require passes while `node dist/main.js` — the
    // "start" script and the bin entry — silently returns "" from the catch.
    // A source check is the only place that gap is visible from the suite.
    const src = readFileSync(join(dirname(fileURLToPath(import.meta.url)), "..", "src", "auth.ts"), "utf8");
    expect(src).not.toMatch(/\brequire\s*\(/);
  });
});
