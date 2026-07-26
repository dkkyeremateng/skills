"""Optional long-term (cross-session) memory. No-op unless MEMORY_BACKEND is set.

Session memory (the running conversation) already ships in the adapter. This
adds memory that persists *across* sessions, scoped by a stable user key
(``MEMORY_USER``, default "default") rather than the per-conversation session id.

Backends (``MEMORY_BACKEND``):
  unset / ""  -> None (session-only; nothing persists across sessions). Default,
                 so ``--fake`` and the smoke tests stay hermetic.
  "local"     -> a zero-dependency JSONL keyword store under ``MEMORY_DIR``
                 (default ~/.agent-builder/memory), one file per user.
  "mem0"      -> the mem0 universal memory layer (optional dep; see memory-guide.md).

Contract:
  recall(query, k=3) -> up to k stored facts most relevant to the query.
  remember(user_msg, answer) -> persist a salient fact from the exchange.

The adapter recalls before a turn and injects the hits into the prompt, then
remembers after the answer. Cautions (write policy, PII, user scoping): see
references/memory-guide.md.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Protocol, runtime_checkable

_DEFAULT_DIR = Path.home() / ".agent-builder" / "memory"


def _terms(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2}


@runtime_checkable
class Memory(Protocol):
    def recall(self, query: str, k: int = 3) -> list[str]: ...
    def remember(self, user_msg: str, answer: str) -> None: ...


class LocalMemory:
    """Zero-dependency per-user JSONL store with keyword retrieval.

    Naive by design (append + term-overlap scoring). Production should extract
    salient facts, dedup, and invalidate contradictions — swap in mem0/Zep for
    that (memory-guide.md)."""

    def __init__(self, root: Path, user: str) -> None:
        self._file = Path(root) / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', user)}.jsonl"

    def remember(self, user_msg: str, answer: str) -> None:
        self._file.parent.mkdir(parents=True, exist_ok=True)
        fact = f"User asked: {user_msg.strip()} — answer: {answer.strip()}"
        with self._file.open("a") as f:
            f.write(json.dumps({"text": fact}) + "\n")

    def recall(self, query: str, k: int = 3) -> list[str]:
        if not self._file.exists():
            return []
        facts: list[str] = []
        for line in self._file.read_text().splitlines():
            if not line.strip():
                continue
            try:
                # One truncated or interleaved write (appends are unlocked)
                # must not make every later turn fail.
                text = json.loads(line)["text"]
            except (ValueError, KeyError, TypeError):
                continue
            if isinstance(text, str):
                facts.append(text)
        q = _terms(query)
        scored = sorted(facts, key=lambda t: len(q & _terms(t)), reverse=True)
        return [t for t in scored if q & _terms(t)][:k]


def get_memory() -> Memory | None:
    """Return the configured long-term memory, or None when disabled (default)."""
    backend = (os.environ.get("MEMORY_BACKEND") or "").lower()
    if not backend:
        return None
    user = os.environ.get("MEMORY_USER") or "default"
    if backend == "local":
        # expanduser/expandvars so a MEMORY_DIR like "~/.foo" or "$HOME/.foo"
        # resolves to the home dir instead of a literal "~" folder under the CWD.
        raw = os.environ.get("MEMORY_DIR")
        root = Path(os.path.expandvars(raw)).expanduser() if raw else _DEFAULT_DIR
        return LocalMemory(root, user)
    if backend == "mem0":
        try:
            from mem0 import Memory as _Mem0  # type: ignore[import-not-found]  # optional dep
        except Exception:
            return None
        return _Mem0Adapter(_Mem0(), user)  # type: ignore[return-value]
    return None


class _Mem0Adapter:
    """Thin adapter so mem0 satisfies the same recall/remember contract."""

    def __init__(self, mem, user: str) -> None:
        self._mem = mem
        self._user = user

    def remember(self, user_msg: str, answer: str) -> None:
        self._mem.add(f"user: {user_msg}\nassistant: {answer}", user_id=self._user)

    def recall(self, query: str, k: int = 3) -> list[str]:
        hits = self._mem.search(query=query, user_id=self._user, limit=k)
        results = hits.get("results", hits) if isinstance(hits, dict) else hits
        return [h.get("memory", "") for h in results][:k]


def inject(memories: list[str], user_msg: str) -> str:
    """Prepend recalled memories to the user message as a context preamble."""
    if not memories:
        return user_msg
    block = "\n".join(f"- {m}" for m in memories)
    return f"Relevant memory from earlier conversations:\n{block}\n\n{user_msg}"
