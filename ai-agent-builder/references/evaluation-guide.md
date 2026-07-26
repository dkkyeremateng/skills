# Evaluation Guide — Scoring Built Agents

Smoke tests prove **wiring**; an eval harness scores **behavior**. Build the harness when the user asks for evaluation, benchmarking, or quality comparison across models — and offer it for any agent intended for production.

## Prerequisite: headless mode

The harness drives the agent programmatically, so the agent MUST support:

```bash
python -m <pkg>.main --prompt "query"          # one turn, final answer on stdout, exit 0
python -m <pkg>.main --prompt "query" --fake   # deterministic offline mode (harness self-test)
```

Every scaffold under `examples/` ships this contract plus a generic harness in `eval/`. Verify headless mode works before wiring evaluation — the harness depends entirely on it.

## Harness layout (shipped in every scaffold)

| File | Role |
|---|---|
| `eval/evaluate.py` | Generic runner + scorer (contains/regex/trajectory/llm_judge) — reuse as-is |
| `eval/ci_gate.py` | Runs the dataset and exits non-zero if the mean score is below a floor — for CI |
| `eval/dataset.jsonl` | **Agent-specific** queries + criteria — you MUST rewrite this per agent |
| `eval/results.jsonl` | Appended results, one JSON object per run (created on first run) |
| `.github/workflows/eval.yml` | Sample CI: offline plumbing gate on every PR + opt-in live quality gate |

The runner passes each turn `--trace <tmpfile>`, so the agent writes its tool
trajectory + usage as JSON; that feeds the `trajectory` scorer and is discarded
otherwise. This relies on the headless `--trace FILE` flag every scaffold ships.

## Dataset format

One JSON object per line:

```jsonc
{
  "query": "What year was ACME founded?",
  "eval_type": "contains",                          // contains | regex | trajectory | llm_judge
  "criteria": [{"answer": "1987", "weight": 1.0}]   // weights sum to 1.0
}
```

### Scoring strategies (all four are implemented in the shipped harness)

- **`contains`** — case-insensitive substring per criterion (`"answer"` key). Deterministic, no LLM, CI-friendly. Use for exact ground-truth facts.
- **`regex`** — Python regex per criterion (`"pattern"` key), e.g. `"£\\d+"` for currency, `"\\b(19|20)\\d{2}\\b"` for years. Use when the answer format varies.
- **`trajectory`** — scores the agent's **tool calls**, not its text. Criteria use a `"tool"` key: `[{"tool": "search_web", "weight": 0.5}, {"tool": "save_file", "weight": 0.5}]`. A criterion scores if that tool was called during the turn. Add item-level `"ordered": true` to also require the listed tools appear in that order (as a subsequence of the actual calls) — else the whole item scores 0. Use to catch agents that reach the right answer the wrong way, or that skip a required step. **Note:** `--fake` mode calls no tools, so trajectory items score 0 offline by design — validate them against a real model.

```json
{"query": "Research ACME and save a summary", "eval_type": "trajectory", "ordered": true,
 "criteria": [{"tool": "search_web", "weight": 0.5}, {"tool": "save_file", "weight": 0.5}]}
```

- **`llm_judge`** — send query + output + criteria (`"answer"` key describing what good looks like) to a judge model, get 0.0–1.0 back. Use for reports/synthesis or paraphrasable answers. Implemented in `evaluate.py._llm_judge`: it honors the OPENAI_* env contract and uses a **stronger, cross-family** judge model (`EVAL_JUDGE_MODEL`, default `gpt-4.1`) with a fixed prompt so scores compare across runs. A cross-family judge avoids the self-preference bias of grading a model with itself. Offline (`--fake`) it returns a deterministic 1.0 for any non-empty output so the harness self-test runs without keys.

Score per item = weighted sum of matched criteria. Multi-criterion example:

```json
{"query": "Summarize ACME's 2025 results", "eval_type": "contains",
 "criteria": [{"answer": "revenue", "weight": 0.4},
              {"answer": "1987", "weight": 0.3},
              {"answer": "acquisition", "weight": 0.3}]}
```

## Running

```bash
python eval/evaluate.py                 # all items against the real model
python eval/evaluate.py --fake          # harness self-test, offline (FAKE-OK item scores 1.0)
```

Results append to `eval/results.jsonl` with `{timestamp, query, eval_type, score, time_taken}`. Aggregate:

```bash
python3 -c "
import json, statistics
s = [json.loads(l)['score'] for l in open('eval/results.jsonl') if l.strip()]
print(f'n={len(s)} avg={statistics.mean(s):.3f} min={min(s):.3f} max={max(s):.3f}')"
```

For model/hardware comparisons, run the same dataset with different `OPENAI_MODEL`/`OPENAI_API_BASE` env values and record which configuration produced each results file.

## Regression gating in CI

`eval/ci_gate.py` runs the dataset through the same scorer and exits non-zero when the mean score falls below a floor — so a prompt, tool, or model change that quietly degrades quality blocks the merge:

```bash
python eval/ci_gate.py --min-score 0.8        # live quality gate (needs API config)
# floor also reads EVAL_MIN_SCORE; prints the 3 lowest-scoring items on failure
```

The shipped `.github/workflows/eval.yml` wires two jobs:
- **offline** (every PR, no secrets): `pytest -q` + `python evaluate.py --fake` — proves the harness, trace plumbing, and scorer run. It does **not** impose a score floor, because fake mode can't answer content evals.
- **live** (opt-in): `ci_gate.py` with a real `OPENAI_API_KEY` secret and `EVAL_MIN_SCORE`. Skips itself cleanly when no key is present.

Set the live floor from a baseline run (a few points below the current mean), not aspirationally — a floor that always fails gets ignored.

## Designing a good dataset

1. **Cover the full pipeline** — for multi-agent builds, include queries that force every delegation edge (orchestrator → each specialist), not just the happy single-agent path. `examples/langgraph-supervisor-agent/eval/dataset.jsonl` shows this, including a `trajectory` item that asserts the researcher's `web_search` fired.
2. **Unambiguous ground truth** — objective facts over opinions; `contains`/`regex` wherever possible, `llm_judge` only where necessary.
3. **Mix complexity** — a few fast factual lookups (CI smoke) plus a few synthesis tasks.
4. **Agent-specific** — a research agent needs retrievable facts; a data agent needs verifiable computations. NEVER ship the scaffold's placeholder dataset as the deliverable.
5. **Human-review the items** — LLM-generated datasets trend toward trivial questions and criteria that don't discriminate good runs from bad ones. Write or carefully review each item.
