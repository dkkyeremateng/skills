/**
 * Lightweight transcript persistence so `--list-sessions` / `--resume` work and
 * headless runs leave a record. Sessions live under
 * `~/.vercel-ai-agent/sessions` (override with `VERCEL_AI_SESSIONS_DIR` so tests
 * stay hermetic). Each session is a JSONL file of {role, text} turns.
 */
import { appendFileSync, existsSync, mkdirSync, readdirSync, readFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";

function dir(): string {
  return process.env.VERCEL_AI_SESSIONS_DIR || join(homedir(), ".vercel-ai-agent", "sessions");
}

function file(name: string): string {
  return join(dir(), `${name}.jsonl`);
}

export function logTurn(name: string, userMsg: string, answer: string): void {
  const d = dir();
  if (!existsSync(d)) mkdirSync(d, { recursive: true });
  appendFileSync(file(name), `${JSON.stringify({ role: "user", text: userMsg })}\n`);
  appendFileSync(file(name), `${JSON.stringify({ role: "assistant", text: answer })}\n`);
}

export function loadTurns(name: string): { role: string; text: string }[] {
  const path = file(name);
  if (!existsSync(path)) return [];
  return readFileSync(path, "utf8")
    .split("\n")
    .filter((l) => l.trim())
    .map((l) => JSON.parse(l));
}

export function listSessions(): { name: string; turns: number }[] {
  const d = dir();
  if (!existsSync(d)) return [];
  return readdirSync(d)
    .filter((f) => f.endsWith(".jsonl"))
    .map((f) => ({ name: f.replace(/\.jsonl$/, ""), turns: loadTurns(f.replace(/\.jsonl$/, "")).length / 2 }));
}
