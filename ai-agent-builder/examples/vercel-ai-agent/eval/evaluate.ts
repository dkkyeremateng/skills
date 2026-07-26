/**
 * Generic eval harness (TS port of the Python scaffolds' evaluate.py).
 *
 * Reads eval/dataset.jsonl — one JSON object per line:
 *   {"query", "eval_type": "contains"|"regex"|"trajectory"|"llm_judge", "criteria": [...], "ordered"?: bool}
 *
 * Runs the agent CLI in a subprocess (with --fake for offline), capturing stdout
 * (the answer) and a --trace JSON file (the tool trajectory), scores each item,
 * appends to eval/results.jsonl, and prints a summary. Importable: ci_gate.ts
 * calls runAll() to fail CI on a score regression.
 *
 *   npx tsx eval/evaluate.ts            # real model (needs API config)
 *   npx tsx eval/evaluate.ts --fake     # offline deterministic model
 */
import { execFile } from "node:child_process";
import { mkdtempSync, readFileSync, appendFileSync, rmSync, existsSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";

const execFileAsync = promisify(execFile);
const EVAL_DIR = dirname(fileURLToPath(import.meta.url));
const MAIN = join(EVAL_DIR, "..", "src", "main.ts");
const DATASET = join(EVAL_DIR, "dataset.jsonl");
const RESULTS = join(EVAL_DIR, "results.jsonl");

interface Criterion {
  answer?: string;
  pattern?: string;
  tool?: string;
  weight?: number;
}
interface Item {
  query: string;
  eval_type: "contains" | "regex" | "trajectory" | "llm_judge";
  criteria: Criterion[];
  ordered?: boolean;
}

export function loadDataset(path = DATASET): Item[] {
  const items: Item[] = [];
  let lineNo = 0;
  for (const line of readFileSync(path, "utf8").split("\n")) {
    lineNo++;
    if (!line.trim()) continue;
    try {
      items.push(JSON.parse(line) as Item);
    } catch {
      // One malformed line must not abort the whole run (and the CI gate with it).
      console.error(`skipping malformed dataset line ${lineNo} in ${path}`);
    }
  }
  return items;
}

/** A missing pattern scores 0 (never a silent auto-pass via RegExp("")), and an
 *  invalid pattern is reported and scored 0 instead of throwing the run away. */
function matchesPattern(pattern: string | undefined, text: string): boolean {
  if (!pattern) {
    console.error("regex criterion has no `pattern` — scoring 0");
    return false;
  }
  try {
    return new RegExp(pattern).test(text);
  } catch (e) {
    console.error(`invalid regex ${JSON.stringify(pattern)} — scoring 0 (${e instanceof Error ? e.message : e})`);
    return false;
  }
}

function orderedSubsequence(expected: string[], actual: string[]): boolean {
  let i = 0;
  for (const a of actual) if (i < expected.length && expected[i] === a) i++;
  return i === expected.length;
}

async function llmJudge(query: string, output: string, criteria: Criterion[], fake: boolean): Promise<number> {
  if (fake) return output.trim() ? 1.0 : 0.0;
  const { generateText } = await import("ai");
  const { createOpenAI } = await import("@ai-sdk/openai");
  const provider = createOpenAI({
    apiKey: process.env.OPENAI_API_KEY || "",
    ...(process.env.OPENAI_API_BASE ? { baseURL: process.env.OPENAI_API_BASE } : {}),
  });
  const model = provider(process.env.EVAL_JUDGE_MODEL || "gpt-4.1");
  const wants = criteria.map((c) => `- ${c.answer ?? ""}`).join("\n");
  const { text } = await generateText({
    model,
    prompt: `Query:\n${query}\n\nAgent output:\n${output}\n\nRate 0.0-1.0 how well the output satisfies ALL of these criteria:\n${wants}\n\nReturn ONLY a float between 0.0 and 1.0.`,
    temperature: 0,
  });
  const v = Number.parseFloat(text.trim());
  return Number.isNaN(v) ? 0 : Math.max(0, Math.min(1, v));
}

async function score(item: Item, stdout: string, tools: { name: string }[], fake: boolean): Promise<number> {
  const { eval_type: t, criteria } = item;
  if (t === "llm_judge") return llmJudge(item.query, stdout, criteria, fake);
  const total = criteria.reduce((s, c) => s + (c.weight ?? 1), 0) || 1;
  if (t === "trajectory") {
    const called = tools.map((x) => x.name);
    if (item.ordered && !orderedSubsequence(criteria.map((c) => c.tool ?? ""), called)) return 0;
    const got = criteria.reduce((s, c) => (called.includes(c.tool ?? "") ? s + (c.weight ?? 1) : s), 0);
    return got / total;
  }
  let got = 0;
  for (const c of criteria) {
    const hit =
      t === "contains"
        ? stdout.toLowerCase().includes((c.answer ?? "").toLowerCase())
        : matchesPattern(c.pattern, stdout);
    if (hit) got += c.weight ?? 1;
  }
  return got / total;
}

async function runItem(item: Item, fake: boolean, timeoutMs: number): Promise<{ score: number; time: number }> {
  const dir = mkdtempSync(join(tmpdir(), "vai-eval-"));
  const tracePath = join(dir, "trace.json");
  const args = ["tsx", MAIN, "--prompt", item.query, "--session", "eval", "--trace", tracePath];
  if (fake) args.push("--fake");
  const start = Date.now();
  let stdout = "";
  let ok = true;
  try {
    // Scope the transcript to this item's temp dir: the harness must not write to
    // (or resume context from) the developer's real ~/.vercel-ai-agent sessions.
    const env = { ...process.env, VERCEL_AI_SESSIONS_DIR: join(dir, "sessions") };
    const r = await execFileAsync("npx", args, { timeout: timeoutMs, env });
    stdout = r.stdout;
  } catch {
    ok = false;
  }
  let tools: { name: string }[] = [];
  if (existsSync(tracePath)) {
    try {
      tools = JSON.parse(readFileSync(tracePath, "utf8")).tools ?? [];
    } catch {
      /* ignore */
    }
  }
  rmSync(dir, { recursive: true, force: true });
  const value = ok ? await score(item, stdout, tools, fake) : 0;
  return { score: Number(value.toFixed(4)), time: (Date.now() - start) / 1000 };
}

export async function runAll(items: Item[], fake: boolean, timeoutMs = 120_000, verbose = true) {
  const results: { query: string; eval_type: string; score: number; time: number }[] = [];
  let i = 0;
  for (const item of items) {
    i++;
    const { score: s, time } = await runItem(item, fake, timeoutMs);
    results.push({ query: item.query, eval_type: item.eval_type, score: s, time });
    if (verbose) console.log(`[${i}/${items.length}] score=${s.toFixed(2)} time=${time.toFixed(2)}s  ${item.query.slice(0, 60)}`);
  }
  return results;
}

async function main() {
  const fake = process.argv.includes("--fake");
  const items = loadDataset();
  if (items.length === 0) {
    console.error("dataset is empty");
    process.exit(1);
  }
  const results = await runAll(items, fake);
  for (const r of results) appendFileSync(RESULTS, `${JSON.stringify({ timestamp: new Date().toISOString(), ...r })}\n`);
  const mean = results.reduce((s, r) => s + r.score, 0) / results.length;
  console.log(`\n${results.length} items | mean score ${mean.toFixed(2)} | results appended to ${RESULTS}`);
}

if (import.meta.url === `file://${process.argv[1]}`) {
  main().catch((e) => {
    console.error(e);
    process.exit(1);
  });
}
