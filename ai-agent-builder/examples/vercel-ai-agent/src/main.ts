#!/usr/bin/env node
/**
 * Entry point.
 *   vercel-ai-agent                     -> interactive streaming REPL
 *   vercel-ai-agent --prompt "hi"       -> headless one-shot (answer on stdout)
 *   --fake                              -> offline deterministic model (no key)
 *   --session ID                        -> conversation id (default "cli")
 *   --model NAME                        -> model override for this run
 *   --no-thinking                       -> suppress the reasoning trace
 *   --trace FILE                        -> with --prompt: write tool trajectory + usage JSON
 *   --list-sessions                     -> list saved sessions and exit
 */
import { writeFileSync } from "node:fs";
import { createInterface } from "node:readline/promises";
import { parseArgs } from "node:util";
import "dotenv/config";
import { modelName } from "./agent.js";
import { compactSession, runTurn } from "./adapter.js";
import { costUsd } from "./pricing.js";
import { listSessions, logTurn } from "./sessions.js";
import { shutdownTracing, traced } from "./tracing.js";

interface CliOpts {
  fake: boolean;
  model?: string;
  think: boolean;
}

async function headless(prompt: string, session: string, o: CliOpts, tracePath?: string): Promise<number> {
  const model = modelName(o.fake, o.model);
  let final = "";
  const toolLog: { name: string; ok: boolean; durationMs: number }[] = [];
  const usage: Record<string, number | null> = { tokensIn: 0, tokensOut: 0, tokensCache: 0, costUsd: null };
  const stream = traced(runTurn(prompt, session, { fake: o.fake, model: o.model, think: o.think }), {
    userMsg: prompt,
    sessionId: session,
    model,
    fake: o.fake,
  });
  for await (const e of stream) {
    if (e.kind === "reasoning") process.stderr.write(`💭 ${e.text}\n`);
    else if (e.kind === "tool_start") process.stderr.write(`▶ ${e.text}\n`);
    else if (e.kind === "tool_end") {
      process.stderr.write(`• ${e.text}\n`);
      toolLog.push({ name: e.tool ?? "", ok: e.ok ?? true, durationMs: e.durationMs ?? 0 });
    } else if (e.kind === "usage" && (e.tokensIn || e.tokensOut)) {
      const cost = costUsd(model, e.tokensIn ?? 0, e.tokensOut ?? 0, e.tokensCache ?? 0);
      usage.tokensIn = e.tokensIn ?? 0;
      usage.tokensOut = e.tokensOut ?? 0;
      usage.tokensCache = e.tokensCache ?? 0;
      usage.costUsd = cost === null ? null : Number(cost.toFixed(6));
      const dollars = cost === null ? "" : ` ≈ $${cost.toFixed(4)}`;
      process.stderr.write(`• tokens: in ${e.tokensIn} / out ${e.tokensOut}${dollars}\n`);
    } else if (e.kind === "final") final = e.text;
    else if (e.kind === "error") {
      process.stderr.write(`error: ${e.text}\n`);
      return 1;
    }
  }
  if (final) logTurn(session, prompt, final);
  if (tracePath) writeFileSync(tracePath, JSON.stringify({ query: prompt, answer: final, tools: toolLog, usage }));
  if (!final.trim()) {
    // No final event, or a blank one: exiting 0 with empty stdout would let CI
    // (and the eval harness) score a broken turn as a pass.
    process.stderr.write("error: no answer produced for this turn\n");
    return 1;
  }
  process.stdout.write(`${final}\n`);
  return 0;
}

async function repl(session: string, o: CliOpts): Promise<void> {
  const rl = createInterface({ input: process.stdin, output: process.stdout });
  const model = modelName(o.fake, o.model);
  process.stdout.write(
    `vercel-ai-agent — ${o.fake ? "offline fake" : model}. Type a message, /compact, or /quit.\n`,
  );
  for (;;) {
    let line: string;
    try {
      line = (await rl.question("❯ ")).trim();
    } catch {
      // stdin reached EOF (Ctrl+D, or a piped/closed stdin): leave quietly.
      process.stdout.write("\n");
      break;
    }
    if (!line) continue;
    if (line === "/quit" || line === "/exit") break;
    if (line === "/compact") {
      // Summarize older turns and rewrite the session so the running context shrinks.
      // The summarizer is a live model call, so a failure must not kill the REPL.
      try {
        const res = await compactSession(session, { fake: o.fake, model: o.model });
        process.stdout.write(
          res.removed === 0
            ? "\x1b[2mnothing to compact yet — not enough history\x1b[0m\n"
            : `\x1b[2mcompacted ${res.removed} message(s) → kept ${res.kept}\x1b[0m\n`,
        );
      } catch (e) {
        process.stdout.write(
          `\x1b[31mcompact failed: ${e instanceof Error ? e.message : String(e)}\x1b[0m\n`,
        );
      }
      continue;
    }
    let wrote = false;
    const stream = traced(runTurn(line, session, { fake: o.fake, model: o.model, think: o.think }), {
      userMsg: line,
      sessionId: session,
      model,
      fake: o.fake,
    });
    for await (const e of stream) {
      if (e.kind === "reasoning") process.stdout.write(`\x1b[2m💭 ${e.text}\x1b[0m\n`);
      else if (e.kind === "tool_start") process.stdout.write(`\x1b[2m▶ ${e.text}\x1b[0m\n`);
      else if (e.kind === "tool_end") process.stdout.write(`\x1b[2m${e.text}\x1b[0m\n`);
      else if (e.kind === "token") {
        process.stdout.write(e.text);
        wrote = true;
      } else if (e.kind === "usage" && (e.tokensIn || e.tokensOut)) {
        const cost = costUsd(model, e.tokensIn ?? 0, e.tokensOut ?? 0, e.tokensCache ?? 0);
        const dollars = cost === null ? "" : ` · $${cost.toFixed(4)}`;
        process.stdout.write(`\n\x1b[2m[${model} · in ${e.tokensIn}/out ${e.tokensOut} tok${dollars}]\x1b[0m\n`);
      } else if (e.kind === "final") {
        if (wrote) process.stdout.write("\n");
        else process.stdout.write(`${e.text}\n`);
        logTurn(session, line, e.text);
      } else if (e.kind === "error") process.stdout.write(`\x1b[31merror: ${e.text}\x1b[0m\n`);
    }
  }
  rl.close();
}

async function main(): Promise<void> {
  const { values } = parseArgs({
    options: {
      prompt: { type: "string" },
      fake: { type: "boolean", default: false },
      session: { type: "string", default: "cli" },
      model: { type: "string" },
      "no-thinking": { type: "boolean", default: false },
      trace: { type: "string" },
      "list-sessions": { type: "boolean", default: false },
      resume: { type: "string" },
    },
  });
  if (values["list-sessions"]) {
    const found = listSessions();
    if (found.length === 0) process.stdout.write("no saved sessions\n");
    for (const s of found) process.stdout.write(`${s.name.padEnd(24)} ${s.turns} turns\n`);
    return;
  }
  const session = values.resume ?? values.session ?? "cli";
  const o: CliOpts = { fake: values.fake ?? false, model: values.model, think: !values["no-thinking"] };
  try {
    if (values.prompt !== undefined) {
      // Set the code and return rather than process.exit(): exit does not flush
      // pending async stdout writes, which truncates piped output (the eval
      // harness reads the answer over a pipe).
      process.exitCode = await headless(values.prompt, session, o, values.trace);
      return;
    }
    await repl(session, o);
  } finally {
    // BatchSpanProcessor buffers; flush before the process is allowed to end.
    await shutdownTracing();
  }
}

main().catch((e) => {
  process.stderr.write(`fatal: ${e instanceof Error ? e.message : String(e)}\n`);
  process.exitCode = 1;
});
