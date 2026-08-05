"""Session transcript persistence (scaffold: HOME-DIR store).

This scaffold is single-agent and conversational — there is no per-session
workspace folder — so the *conversation* record lives directly under the home
dir: one JSONL file per session id (``<store>/<session_id>.jsonl``). That lets
``/sessions`` / ``--list-sessions`` list saved conversations and
``/resume NAME`` / ``--resume NAME`` replay one.

``CREWAI_AGENT_SESSIONS_DIR`` overrides the store root so tests stay hermetic.
Note: replaying a transcript restores the *visible* conversation, not the
model's in-process memory — a fresh crew is built per turn (CrewAI holds no
state across kickoffs with memory disabled).
"""

from __future__ import annotations

import json
import re
import os
import time
from pathlib import Path


ENV_VAR = "CREWAI_AGENT_SESSIONS_DIR"


def store_dir() -> Path:
    """Root under which per-session transcripts live (env-overridable)."""
    return Path(
        os.environ.get(ENV_VAR)
        or Path.home() / f".{__package__.replace('_', '-')}" / "sessions"
    )


def _safe_id(session_id: str) -> str:
    """A session id becomes a filename and is user input (``--session``,
    ``/resume``), so keep it inside the store dir: no separators, no traversal."""
    # Cap the length too: the ".jsonl" suffix pushes a long id past the 255-byte
    # filename limit, and the resulting OSError would land *after* the model call
    # was billed but *before* the answer was printed.
    return re.sub(r"[^A-Za-z0-9_.-]", "_", session_id).strip(".")[:120] or "session"


def _session_file(session_id: str) -> Path:
    return store_dir() / f"{_safe_id(session_id)}.jsonl"


def log_turn(session_id: str, query: str, answer: str) -> None:
    """Append one (query, answer) turn to the session's transcript."""
    rec = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "query": query, "answer": answer}
    path = _session_file(session_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def read_transcript(session_id: str) -> list[dict]:
    """Every recorded turn, oldest first; tolerant of partial/corrupt lines."""
    path = _session_file(session_id)
    if not path.exists():
        return []
    turns: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            turns.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return turns


def list_sessions() -> list[dict]:
    """Saved sessions under the store root, most-recently-modified first.

    Each entry: ``{name, turns, mtime}`` where ``name`` (the ``.jsonl`` stem) is
    what ``--session`` / ``--resume`` / ``/resume`` take."""
    base = store_dir()
    if not base.exists():
        return []
    out: list[dict] = []
    for p in sorted(base.glob("*.jsonl")):
        if not p.is_file():
            continue
        out.append({
            "name": p.stem,
            "mtime": p.stat().st_mtime,
            "turns": len(read_transcript(p.stem)),
        })
    out.sort(key=lambda s: s["mtime"], reverse=True)
    return out


def session_exists(name: str) -> bool:
    return _session_file(name).exists()
