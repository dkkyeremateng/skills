"""CLI entry point.

- no args             -> launch the Textual chat TUI
- --prompt TEXT       -> headless one-shot: status to stderr, final answer to stdout
- "TEXT" (positional) -> same as --prompt
- --once TEXT         -> TUI smoke mode: auto-submit one query and exit
- --fake              -> deterministic offline fake LLM (combines with all modes)
- --session ID        -> named session id (its transcript is shared/resumable)
- --resume NAME       -> resume a saved session (alias of --session)
- --list-sessions     -> print saved sessions and exit
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys

from dotenv import load_dotenv


def _handle_login(name: str) -> int:
    """`--login NAME` stores a key; bare `--login` lists what's stored.

    Model-free: this must never build an agent or need a key of its own.
    """
    import getpass

    from . import auth

    if not name:
        stored, current = auth.providers(), auth.active()
        if not stored:
            print("no stored credentials — `--login NAME` to add one")
            print("falling back to OPENAI_API_KEY / OPENAI_API_BASE")
            return 0
        print("stored credentials:")
        for n in stored:
            print(f"  {n}{'  <- active' if n == current else ''}")
        return 0
    if name in auth.providers():
        auth.activate(name)
        print(f"signed in: {name}")
        return 0
    try:
        # getpass, not input(): the key must not land in shell history, a scroll
        # buffer, or a screen recording.
        key = getpass.getpass(f"API key for {name}: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nlogin cancelled", file=sys.stderr)
        return 1
    if not key:
        print("no key entered", file=sys.stderr)
        return 1
    auth.set_credential(name, {
        "type": "api_key",
        "key": key,
        "base_url": os.environ.get("OPENAI_API_BASE", ""),
        "model": os.environ.get("OPENAI_MODEL", ""),
    })
    print(f"signed in: {name}  ->  {auth.auth_file()}")
    return 0


def _handle_logout(name: str) -> int:
    from . import auth

    if name:
        print(f"removed credential: {name}" if auth.forget(name) else f"no such provider: {name}")
        return 0
    current = auth.active()
    if auth.deactivate():
        print(f"signed out of {current} (still stored — `--login {current}` to switch back)")
    else:
        print("not signed in")
    return 0


def _headless(
    prompt: str,
    session: str | None,
    fake: bool,
    think: bool = True,
    trace_path: str | None = None,
) -> int:
    from . import sessions
    from .adapter import run_turn
    from .pricing import cost_usd
    from .tracing import traced

    sid = session or "cli"  # headless persists to a real id (default "cli")
    model = "scripted-fake" if fake else (os.environ.get("OPENAI_MODEL") or "gpt-4.1-mini")

    async def go() -> int:
        code = 1  # stream ending without a final event is a failure
        final = ""
        tools: list[dict] = []  # ordered tool trajectory for --trace / trajectory eval
        usage = {"tokens_in": 0, "tokens_out": 0, "tokens_cache": 0, "cost_usd": None}
        async for ev in traced(
            run_turn(prompt, sid, fake=fake, think=think),
            user_msg=prompt, session_id=sid, model=model, fake=fake,
        ):
            if ev.kind == "status":
                print(f"• {ev.text}", file=sys.stderr)
            elif ev.kind == "tool_end":
                tools.append({"name": ev.tool, "ok": ev.ok, "duration": round(ev.duration, 3)})
            elif ev.kind == "usage" and (ev.tokens_in or ev.tokens_out or ev.tokens_cache):
                # Usage may stream as per-call deltas; accumulate so the trace +
                # line report the turn total, not just the last call.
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
                print(ev.text)
                # A blank answer is a failed turn too: exiting 0 with empty
                # stdout would let CI (and the eval harness) score it as a pass.
                if not final.strip():
                    print("error: no answer produced for this turn", file=sys.stderr)
                code = 0 if final.strip() else 1
            elif ev.kind == "error":
                # Mask any stored secret the provider echoed back into the message
                # before it reaches stderr and, from there, the CI log.
                from . import auth

                print(f"error: {auth.redact(ev.text)}", file=sys.stderr)
                code = 1
        if final:
            sessions.log_turn(sid, prompt, final)
        if trace_path is not None:
            # Machine-readable trajectory for eval_type "trajectory" (evaluate.py).
            with open(trace_path, "w") as f:
                json.dump({"query": prompt, "answer": final, "tools": tools, "usage": usage}, f)
        return code

    return asyncio.run(go())


def cli(argv: list[str] | None = None) -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(
        prog="crewai-agent",
        description="Two-agent CrewAI crew (researcher + writer) over a topic.",
    )
    parser.add_argument("query", nargs="?", help="topic (headless; same as --prompt)")
    parser.add_argument("--prompt", help="run one headless turn on this topic, then exit")
    parser.add_argument("--once", help="TUI smoke mode: auto-submit one query and exit")
    parser.add_argument(
        "--fake", action="store_true", help="use the deterministic offline fake LLM"
    )
    parser.add_argument("--session", help="named session id (share/resume its transcript)")
    parser.add_argument(
        "--resume", metavar="NAME", help="resume a saved session (alias of --session)"
    )
    parser.add_argument(
        "--list-sessions", action="store_true", help="list saved sessions and exit"
    )
    parser.add_argument(
        "--login",
        nargs="?",
        const="",
        metavar="NAME",
        help=(
            "store a provider credential and exit — it outranks OPENAI_API_KEY. "
            "Bare --login lists what's stored; no model needed"
        ),
    )
    parser.add_argument(
        "--logout",
        nargs="?",
        const="",
        metavar="NAME",
        help=(
            "stop using the stored credential and exit; it stays stored, so "
            "switching back needs no re-entry. --logout NAME deletes it"
        ),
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
    args = parser.parse_args(argv)

    if args.login is not None:
        sys.exit(_handle_login(args.login))

    if args.logout is not None:
        sys.exit(_handle_logout(args.logout))

    if args.list_sessions:
        from . import sessions as _sessions

        found = _sessions.list_sessions()
        if not found:
            print("no saved sessions")
        for s in found:
            print(f"{s['name']:<28} {s['turns']} turns")
        raise SystemExit(0)

    # --resume first: --session defaults to "cli" (always truthy), so the other
    # order would make --resume unreachable whenever both are on the line.
    session = args.resume or args.session
    prompt = args.prompt if args.prompt is not None else args.query
    if prompt is not None:
        raise SystemExit(_headless(prompt, session, args.fake, args.think, args.trace))

    from .tui import AgentApp

    app = AgentApp(fake=args.fake, once=args.once, session_id=session, think=args.think)
    app.run()
    raise SystemExit(app.return_code or 0)


if __name__ == "__main__":
    cli()
