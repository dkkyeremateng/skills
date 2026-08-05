/**
 * State-transition matrix — the seams between turns, not the turns themselves.
 *
 * Every bug found reviewing these scaffolds so far has lived in a *transition*
 * rather than in a turn: switching model mid-conversation, cancelling,
 * compacting and continuing, a turn after an error. The rest of the suite
 * exercises one turn at a time with one set of settings, which is exactly the
 * shape that lets those through.
 *
 * Each test drives a sequence of turns across a change in state and asserts the
 * agent still works afterwards. All offline (`fake: true`).
 *
 * Scope: these assert *liveness* — that a transition never leaves the agent
 * unable to answer — not *continuity* (that the conversation survived), which
 * is asserted in the smoke suite where the storage shape is known. A transition
 * can pass here and still have lost the conversation.
 */
import { mkdtempSync, rmSync, appendFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { beforeEach, describe, expect, it } from "vitest";

import { compactSession, resetSession, runTurn } from "../src/adapter.js";
import type { AgentEvent } from "../src/events.js";

async function turn(msg: string, sid: string, opts: Record<string, unknown> = {}) {
  const events: AgentEvent[] = [];
  for await (const ev of runTurn(msg, sid, { fake: true, ...opts })) events.push(ev);
  return {
    final: events.find((e) => e.kind === "final")?.text,
    errors: events.filter((e) => e.kind === "error").map((e) => e.text),
    kinds: events.map((e) => e.kind),
  };
}

function ok(result: Awaited<ReturnType<typeof turn>>, label: string) {
  expect(result.errors, label).toEqual([]);
  expect(result.final?.trim(), label).toBeTruthy();
}

describe("state transitions", () => {
  const dir = mkdtempSync(join(tmpdir(), "transitions-"));

  beforeEach(() => {
    process.env.VERCEL_AI_SESSIONS_DIR = join(dir, `s-${Math.random()}`);
    delete process.env.MEMORY_BACKEND;
    delete process.env.AGENT_AUTO_COMPACT;
  });

  it("answers after a model switch", async () => {
    const sid = "t-model";
    resetSession(sid);
    ok(await turn("first", sid), "before switch");
    ok(await turn("second", sid, { model: "gpt-4o" }), "after model switch");
    ok(await turn("third", sid, { model: "gpt-4o", think: false }), "after thinking toggle");
  });

  it("answers after switching back", async () => {
    const sid = "t-switch-back";
    resetSession(sid);
    ok(await turn("first", sid), "original");
    ok(await turn("second", sid, { model: "gpt-4o" }), "switched");
    ok(await turn("third", sid), "switched back");
  });

  it("answers after a reset", async () => {
    const sid = "t-reset";
    resetSession(sid);
    ok(await turn("first", sid), "before reset");
    resetSession(sid);
    ok(await turn("after a reset", sid), "after reset");
  });

  it("answers after compaction", async () => {
    const sid = "t-compact";
    resetSession(sid);
    for (let i = 0; i < 5; i++) ok(await turn(`turn ${i}`, sid), `seed ${i}`);
    await compactSession(sid, { fake: true });
    ok(await turn("after compaction", sid), "post-compact");
  });

  it("treats compaction on a fresh session as a no-op, not a broken one", async () => {
    const sid = "t-compact-empty";
    resetSession(sid);
    const res = await compactSession(sid, { fake: true });
    expect(res.removed).toBe(0);
    ok(await turn("still works", sid), "post-noop-compact");
  });

  it("answers after a turn is abandoned mid-stream", async () => {
    // Breaking out of a for-await calls the generator's return(), the same path
    // a cancelled turn takes. Leftover adapter state would surface next turn.
    const sid = "t-cancel";
    resetSession(sid);
    for await (const _ of runTurn("interrupted", sid, { fake: true })) break;
    ok(await turn("after a cancel", sid), "post-cancel");
  });

  it("keeps other sessions working after one is abandoned", async () => {
    resetSession("t-cancel-a");
    resetSession("t-cancel-b");
    for await (const _ of runTurn("interrupted", "t-cancel-a", { fake: true })) break;
    ok(await turn("unaffected", "t-cancel-b"), "other session");
  });

  it("keeps sessions isolated from each other", async () => {
    resetSession("t-iso-a");
    resetSession("t-iso-b");
    ok(await turn("alpha's secret is 12345", "t-iso-a"), "a");
    const result = await turn("what is the secret?", "t-iso-b");
    ok(result, "b");
    expect(result.final).not.toContain("12345");
  });

  it.each(["", "   ", "\n", "?".repeat(500)])(
    "ends in exactly one terminal event for %j",
    async (prompt) => {
      const sid = "t-odd";
      resetSession(sid);
      const events: AgentEvent[] = [];
      for await (const ev of runTurn(prompt, sid, { fake: true })) events.push(ev);
      const terminal = events.filter((e) => e.kind === "final" || e.kind === "error");
      expect(terminal).toHaveLength(1);
    },
  );

  it("stays stable across repeated turns", async () => {
    const sid = "t-repeat";
    resetSession(sid);
    for (let i = 0; i < 10; i++) ok(await turn(`turn ${i}`, sid), `turn ${i}`);
  });

  it("answers after the memory store is corrupted between turns", async () => {
    const mem = mkdtempSync(join(tmpdir(), "transitions-mem-"));
    process.env.MEMORY_BACKEND = "local";
    process.env.MEMORY_DIR = mem;
    process.env.MEMORY_USER = "transitions";
    const sid = "t-mem-corrupt";
    resetSession(sid);
    try {
      ok(await turn("remember: the falcon ships friday", sid), "before corruption");
      appendFileSync(join(mem, "transitions.jsonl"), '{"text": "truncated\n');
      ok(await turn("when does it ship?", sid), "after corruption");
    } finally {
      rmSync(mem, { recursive: true, force: true });
      delete process.env.MEMORY_BACKEND;
      delete process.env.MEMORY_DIR;
      delete process.env.MEMORY_USER;
    }
  });
});
