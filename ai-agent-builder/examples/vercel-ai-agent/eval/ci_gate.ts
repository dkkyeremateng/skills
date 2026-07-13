/**
 * Fail CI when the eval mean score regresses below a floor.
 *   npx tsx eval/ci_gate.ts --min-score 0.8      # live quality gate
 * The floor also reads EVAL_MIN_SCORE (default 0.8). --fake can't answer content
 * evals, so run the gate live and use `evaluate.ts --fake` for the offline
 * plumbing check (see .github/workflows/eval.yml).
 */
import { loadDataset, runAll } from "./evaluate.js";

async function main() {
  const fake = process.argv.includes("--fake");
  const flagIdx = process.argv.indexOf("--min-score");
  const minScore = flagIdx >= 0 ? Number(process.argv[flagIdx + 1]) : Number(process.env.EVAL_MIN_SCORE ?? "0.8");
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
