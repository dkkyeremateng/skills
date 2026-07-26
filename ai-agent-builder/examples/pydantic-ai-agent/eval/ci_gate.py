#!/usr/bin/env python3
"""Fail CI when the eval score regresses below a threshold.

Runs the dataset through the same harness evaluate.py uses, then exits non-zero
if the mean score is under the floor. Wire it into a GitHub Action (see
.github/workflows/eval.yml) so a prompt/tool/model change that drops quality
blocks the merge.

Usage:
    python eval/ci_gate.py --min-score 0.8            # real model quality gate
    python eval/ci_gate.py --fake --min-score 0.5     # only for a fake-passable set

The floor also reads EVAL_MIN_SCORE if --min-score is omitted (default 0.8).
Note: --fake can't answer content evals, so a content dataset scores low
offline by design — run the gate live, and use `evaluate.py --fake` for the
offline plumbing check (see .github/workflows/eval.yml).
"""

import argparse
import os
import sys

from evaluate import DATASET, load_dataset, run_all


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate CI on the eval mean score")
    parser.add_argument("--fake", action="store_true",
                        help="run the offline fake model (plumbing gate)")
    # Resolved after parsing, not as the default: reading EVAL_MIN_SCORE while
    # the parser is built would let a malformed value raise ValueError before
    # even --help could run.
    parser.add_argument("--min-score", type=float, default=None,
                        help="minimum acceptable mean score "
                             "(default: $EVAL_MIN_SCORE, else 0.8)")
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()

    if args.min_score is None:
        floor = os.environ.get("EVAL_MIN_SCORE", "0.8")
        try:
            args.min_score = float(floor)
        except ValueError:
            print(f"EVAL_MIN_SCORE must be a number, got {floor!r}", file=sys.stderr)
            return 2

    items = load_dataset(DATASET)
    if not items:
        print("dataset is empty", file=sys.stderr)
        return 1

    results = run_all(items, args.fake, args.timeout)
    mean = sum(r["score"] for r in results) / len(results)
    ok = mean >= args.min_score
    status = "PASS" if ok else "FAIL"
    print(f"\n[{status}] mean score {mean:.3f} (floor {args.min_score:.3f}) "
          f"over {len(results)} items")
    if not ok:
        worst = sorted(results, key=lambda r: r["score"])[:3]
        for r in worst:
            print(f"  low: {r['score']:.2f}  {r['query'][:60]}", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
