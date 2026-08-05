"""Entry point.

- ``langgraph-supervisor-agent``               -> Textual chat TUI
- ``langgraph-supervisor-agent --prompt "hi"`` -> headless one-shot (answer on stdout,
                                       status/reasoning lines on stderr)
- ``--once "hi"``                   -> TUI smoke mode: auto-submit one query
                                       and exit after the answer
- ``--fake``                        -> offline deterministic model (no API key)
- ``--session ID``                  -> conversation id (default "cli")
- ``--resume NAME``                 -> resume a saved session (replays it in
                                       the TUI; alias of --session for a saved
                                       one in headless)
- ``--list-sessions``               -> list saved sessions and exit
"""

import argparse
import asyncio
import json
import os
import sys

from dotenv import load_dotenv


def cli() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(
        prog="langgraph-supervisor-agent",
        description=(
            "LangGraph supervisor team (supervisor + researcher + writer): "
            "Textual TUI by default, headless with --prompt."
        ),
    )
    parser.add_argument(
        "--prompt", help="run one turn headlessly and print the answer"
    )
    parser.add_argument(
        "--once", help="TUI smoke mode: auto-submit one query and exit"
    )
    parser.add_argument(
        "--fake",
        action="store_true",
        help="use the offline deterministic fake model",
    )
    parser.add_argument(
        "--session", default="cli", help='session id (default "cli")'
    )
    parser.add_argument(
        "--resume",
        metavar="NAME",
        help="resume a saved session (replay its transcript in the TUI)",
    )
    parser.add_argument(
        "--list-sessions",
        action="store_true",
        help="list saved sessions and exit",
    )
    parser.add_argument(
        "--no-thinking",
        dest="think",
        action="store_false",
        help="disable the model's reasoning trace (💭 panels)",
    )
    parser.add_argument(
        "--trace",
        metavar="FILE",
        help="with --prompt: write the tool trajectory + usage as JSON to FILE",
    )
    args = parser.parse_args()

    if args.list_sessions:
        from . import sessions as _sessions

        found = _sessions.list_sessions()
        if not found:
            print("no saved sessions")
        for s in found:
            print(f"{s['name']:<28} {s['turns']} turns")
        sys.exit(0)

    session_id = args.resume or args.session

    if args.prompt is not None:
        sys.exit(
            asyncio.run(
                _headless(args.prompt, session_id, args.fake, args.think, args.trace)
            )
        )

    from .tui import AgentApp

    app = AgentApp(
        fake=args.fake, once=args.once, session_id=session_id, think=args.think
    )
    app.run()
    sys.exit(app.return_code or 0)


async def _headless(
    prompt: str,
    session_id: str,
    fake: bool,
    think: bool = True,
    trace_path: str | None = None,
) -> int:
    from . import sessions
    from .adapter import run_turn
    from .pricing import cost_usd
    from .tracing import traced

    model = "scripted-fake" if fake else (os.environ.get("OPENAI_MODEL") or "gpt-4.1-mini")
    final: str | None = None
    tools: list[dict] = []  # ordered tool trajectory for --trace / trajectory eval
    usage = {"tokens_in": 0, "tokens_out": 0, "tokens_cache": 0, "cost_usd": None}
    async for ev in traced(
        run_turn(prompt, session_id, fake=fake, think=think),
        user_msg=prompt, session_id=session_id, model=model, fake=fake,
    ):
        if ev.kind == "status":
            print(f"• {ev.text}", file=sys.stderr)
        elif ev.kind == "reasoning":
            print(f"💭 {ev.text}", file=sys.stderr)
        elif ev.kind == "tool_start":
            print(f"▶ {ev.text}", file=sys.stderr)
        elif ev.kind == "tool_end":
            print(f"• {ev.text}", file=sys.stderr)
            tools.append({"name": ev.tool, "ok": ev.ok, "duration": round(ev.duration, 3)})
        elif ev.kind == "usage" and (ev.tokens_in or ev.tokens_out or ev.tokens_cache):
            # Usage streams as per-call deltas; accumulate so the trace + line
            # report the turn total, not just the last call.
            usage["tokens_in"] += ev.tokens_in
            usage["tokens_out"] += ev.tokens_out
            usage["tokens_cache"] += ev.tokens_cache
            cost = cost_usd(
                model, usage["tokens_in"], usage["tokens_out"], usage["tokens_cache"]
            )
            usage["cost_usd"] = round(cost, 6) if cost is not None else None
            cache = f" / cache {usage['tokens_cache']}" if usage["tokens_cache"] else ""
            dollars = f" ≈ ${cost:.4f}" if cost is not None else ""
            print(
                f"• tokens: in {usage['tokens_in']} / out {usage['tokens_out']}{cache}{dollars}",
                file=sys.stderr,
            )
        elif ev.kind == "final":
            final = ev.text
        elif ev.kind == "error":
            print(f"error: {ev.text}", file=sys.stderr)
            return 1
    if final is None or not final.strip():
        # No final event, or a blank one: exiting 0 with empty stdout would let
        # CI (and the eval harness) score a broken turn as a pass.
        print("error: no answer produced for this turn", file=sys.stderr)
        return 1
    sessions.log_turn(session_id, prompt, final)
    if trace_path is not None:
        # Machine-readable trajectory for eval_type "trajectory" (evaluate.py).
        with open(trace_path, "w") as f:
            json.dump({"query": prompt, "answer": final, "tools": tools, "usage": usage}, f)
    print(final)
    return 0


if __name__ == "__main__":
    cli()
