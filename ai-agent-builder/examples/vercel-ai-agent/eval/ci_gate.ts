/**
 * Fail CI when the eval mean score regresses below a floor.
 *   npx tsx eval/ci_gate.ts --min-score 0.8      # live quality gate
 * The floor also reads EVAL_MIN_SCORE (default 0.8). --fake can't answer content
 * evals, so run the gate live and use `evaluate.ts --fake` for the offline
 * plumbing check (see .github/workflows/eval.yml).
 */
import { loadDataset, runAll } from "./evaluate.js";

// Resolve the floor, refusing anything that would turn into NaN — `mean >= NaN`
// is always false, so a typo'd flag would silently fail every run.
function resolveMinScore(argv: string[]): number {
  const flagIdx = argv.indexOf("--min-score");
  const [source, raw] =
    flagIdx >= 0 ? ["--min-score", argv[flagIdx + 1]] : ["EVAL_MIN_SCORE", process.env.EVAL_MIN_SCORE ?? "0.8"];
  const value = raw === undefined || raw.trim() === "" ? Number.NaN : Number(raw);
  if (!Number.isFinite(value)) {
    console.error(`${source} needs a number (got ${raw === undefined ? "no value" : JSON.stringify(raw)})`);
    process.exit(2);
  }
  return value;
}

async function main() {
  const fake = process.argv.includes("--fake");
  const minScore = resolveMinScore(process.argv);
  const items = loadDataset();
  if (items.length === 0) {
    console.error("dataset is empty");
    process.exit(1);
  }
  const results = await runAll(items, fake);
  const mean = results.reduce((s, r) => s + r.score, 0) / results.length;
  const ok = mean >= minScore;
  console.log(`\n[${ok ? "PASS" : "FAIL"}] mean score ${mean.toFixed(3)} (floor ${minScore.toFixed(3)}) over ${results.length} items`);
  if (!ok) {
    for (const r of [...results].sort((a, b) => a.score - b.score).slice(0, 3)) {
      console.error(`  low: ${r.score.toFixed(2)}  ${r.query.slice(0, 60)}`);
    }
  }
  process.exit(ok ? 0 : 1);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
