#!/usr/bin/env python3
"""Generic eval harness (stdlib + optional openai for llm_judge).

Reads eval/dataset.jsonl — one JSON object per line:
    {"query": str,
     "eval_type": "contains" | "regex" | "trajectory" | "llm_judge",
     "criteria": [ ... ],           # shape depends on eval_type (see below)
     "ordered": bool}               # trajectory only, optional

Scoring strategies:
  contains    criteria: [{"answer": str, "weight": float}]   substring match
  regex       criteria: [{"pattern": str, "weight": float}]  re.search match
  trajectory  criteria: [{"tool": str, "weight": float}]     tool was called
              (set item "ordered": true to require the listed order as a
              subsequence of the actual calls)
  llm_judge   criteria: [{"answer": str, "weight": float}]   a stronger judge
              model rates how well the output meets each described criterion

For each item it runs the agent CLI in a subprocess (capturing stdout for the
answer and a --trace JSON file for the tool trajectory), scores it, appends a
result line to eval/results.jsonl, and prints a summary. Importable: ci_gate.py
calls run_all() to fail CI on a score regression.

Each subprocess is isolated (see _item_env): its session transcript goes to a
temp dir instead of the user's real session store, and long-term memory is off
so one item's answer can't be recalled while scoring a later one. A single item
never aborts the run — a timeout or a scoring error scores 0.0 and the run
continues.

Usage:
    python eval/evaluate.py            # real model (needs API config)
    python eval/evaluate.py --fake     # offline deterministic model
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path

PKG = "langgraph_supervisor_agent"
EVAL_DIR = Path(__file__).resolve().parent
DATASET = EVAL_DIR / "dataset.jsonl"
RESULTS = EVAL_DIR / "results.jsonl"


def load_dataset(path: Path) -> list[dict]:
    items = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def _ordered_subsequence(expected: list[str], actual: list[str]) -> bool:
    """True if every name in ``expected`` appears in ``actual`` in that order."""
    it = iter(actual)
    return all(any(name == a for a in it) for name in expected)


def _llm_judge(query: str, output: str, criteria: list[dict], fake: bool) -> float:
    """Rate output against criteria with a stronger judge model. Returns 0.0–1.0.

    Offline (``fake``): no network — return a deterministic 1.0 if the agent
    produced any output, so the harness self-test exercises the path without
    keys. Real mode: one chat-completion call honoring the OPENAI_* env
    contract; the judge model defaults to a cross-family stronger model and is
    overridable with EVAL_JUDGE_MODEL.
    """
    if fake:
        return 1.0 if output.strip() else 0.0
    try:
        from openai import OpenAI
    except Exception:
        print("  (llm_judge needs `openai`; scoring 0.0)", file=sys.stderr)
        return 0.0
    wants = "\n".join(f"- {c.get('answer', '')}" for c in criteria)
    prompt = (
        f"Query:\n{query}\n\nAgent output:\n{output}\n\n"
        f"Rate 0.0-1.0 how well the output satisfies ALL of these criteria:\n"
        f"{wants}\n\nReturn ONLY a float between 0.0 and 1.0."
    )
    # Honor the same OpenAI-compatible contract as the agent under test
    # (OPENAI_API_BASE, key defaulting to "dummy" for keyless local servers),
    # so a local/proxy setup judges against that endpoint instead of silently
    # falling back to api.openai.com.
    base_url = os.environ.get("OPENAI_API_BASE") or None
    api_key = os.environ.get("OPENAI_API_KEY") or ("dummy" if base_url else None)
    client = OpenAI(base_url=base_url, api_key=api_key)
    model = os.environ.get("EVAL_JUDGE_MODEL", "gpt-4.1")
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    try:
        return max(0.0, min(1.0, float((resp.choices[0].message.content or "").strip())))
    except (ValueError, AttributeError):
        return 0.0


def score(item: dict, stdout: str, tools: list[dict], fake: bool) -> float:
    eval_type, criteria = item["eval_type"], item.get("criteria", [])
    if eval_type == "llm_judge":
        return _llm_judge(item["query"], stdout, criteria, fake)

    total = sum(c.get("weight", 1.0) for c in criteria) or 1.0
    if eval_type == "trajectory":
        called = [str(t.get("name", "")) for t in tools]
        if item.get("ordered"):
            expected = [c["tool"] for c in criteria]
            if not _ordered_subsequence(expected, called):
                return 0.0
        got = sum(c.get("weight", 1.0) for c in criteria if c["tool"] in called)
        return got / total

    got = 0.0
    for c in criteria:
        if eval_type == "contains":
            hit = c["answer"].lower() in stdout.lower()
        elif eval_type == "regex":
            hit = re.search(c["pattern"], stdout) is not None
        else:
            raise ValueError(f"unknown eval_type: {eval_type!r}")
        if hit:
            got += c.get("weight", 1.0)
    return got / total


def _item_env(sessions_dir: str) -> dict[str, str]:
    """Environment for one agent subprocess: the current one, but isolated.

    Sessions go to ``sessions_dir`` — otherwise ``--session eval`` appends to the
    user's real ~/.<agent>/sessions/eval.jsonl on every run. Long-term memory is
    disabled ("" reads as no backend) so an inherited MEMORY_BACKEND can't recall
    an earlier item's answer while a later one is being scored.
    """
    env = os.environ.copy()
    env[import_module(f"{PKG}.sessions").ENV_VAR] = sessions_dir
    env["MEMORY_BACKEND"] = ""
    return env


def _result(item: dict, value: float, elapsed: float) -> dict:
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "query": item["query"],
        "eval_type": item["eval_type"],
        "score": round(value, 4),
        "time_taken": round(elapsed, 3),
    }


def run_item(item: dict, fake: bool, timeout: float) -> dict:
    with tempfile.NamedTemporaryFile("r", suffix=".json", delete=False) as tf:
        trace_path = tf.name
    try:
        cmd = [sys.executable, "-m", f"{PKG}.main", "--prompt", item["query"],
               "--session", "eval", "--trace", trace_path]
        if fake:
            cmd.append("--fake")
        start = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="eval-sessions-") as sessions_dir:
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True,
                                      timeout=timeout, env=_item_env(sessions_dir))
            except subprocess.TimeoutExpired:
                # One hung item scores 0 and the run carries on; aborting the
                # whole eval (and the CI gate) on it would hide every other score.
                elapsed = time.perf_counter() - start
                print(f"  (timed out after {timeout:g}s; scoring 0.0)", file=sys.stderr)
                return _result(item, 0.0, elapsed)
            elapsed = time.perf_counter() - start
        tools: list[dict] = []
        try:
            with open(trace_path) as f:
                tools = json.load(f).get("tools", [])
        except (OSError, json.JSONDecodeError):
            pass
        if proc.returncode != 0:
            value = 0.0
        else:
            try:
                value = score(item, proc.stdout, tools, fake)
            except Exception as e:  # noqa: BLE001 — judge/network/bad eval_type
                print(f"  (scoring failed: {e}; scoring 0.0)", file=sys.stderr)
                value = 0.0
    finally:
        Path(trace_path).unlink(missing_ok=True)
    return _result(item, value, elapsed)


def run_all(items: list[dict], fake: bool, timeout: float, verbose: bool = True) -> list[dict]:
    results = []
    for i, item in enumerate(items, 1):
        result = run_item(item, fake, timeout)
        results.append(result)
        if verbose:
            print(f"[{i}/{len(items)}] score={result['score']:.2f} "
                  f"time={result['time_taken']:.2f}s  {item['query'][:60]}")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Score the agent against eval/dataset.jsonl"
    )
    parser.add_argument("--fake", action="store_true",
                        help="run the agent with its offline fake model")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--timeout", type=float, default=120.0,
                        help="per-item subprocess timeout in seconds")
    args = parser.parse_args()

    items = load_dataset(args.dataset)
    if not items:
        print("dataset is empty", file=sys.stderr)
        return 1

    results = run_all(items, args.fake, args.timeout)

    with RESULTS.open("a") as f:
        for result in results:
            f.write(json.dumps(result) + "\n")

    mean = sum(r["score"] for r in results) / len(results)
    print(f"\n{len(results)} items | mean score {mean:.2f} | "
          f"results appended to {RESULTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
