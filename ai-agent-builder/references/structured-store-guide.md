# Structured-Store Guide — Durable, Queryable Records

A third thing gets called "memory," distinct from the two in `memory-guide.md`:

- **Session memory** — the running conversation (shipped; see memory-guide).
- **Long-term / semantic memory** — fuzzy facts recalled by similarity (opt-in `memory.py`; see memory-guide).
- **Structured store** — *exact, queryable records* the agent ingests or produces: imported rows, extracted entities, a catalog, computed results, anything you later filter/aggregate by field. This is a small SQLite table the agent reads and writes through tools — **not** a transcript (that's `sessions.py`) and **not** fuzzy recall (that's `memory.py`).

Read this guide when the agent must **persist structured data and query it back across turns** — "import this file and analyze it," "remember these records," "build up a catalog," "extract entities into a table I can filter." Default to *not* adding it otherwise; session memory + long-term memory cover conversational needs.

## When it's the right tool

| Need | Use |
|---|---|
| "What did we say earlier this chat?" | Session memory (shipped) |
| "Remember I prefer metric units" (fuzzy, cross-session) | Long-term `memory.py` |
| "Import this CSV / these 500 rows and let me query them" | **Structured store (this guide)** |
| "Filter/aggregate records by field, idempotently re-import" | **Structured store** |
| Raw conversation replay | `sessions.py` transcript |

Signals: an **import/ingest** step, **query/filter by field**, **idempotent re-import** (re-loading the same source shouldn't duplicate), or **aggregation** (sums, counts, time series).

## The store module

Copy this into the package as `store.py` (stdlib only — `sqlite3`, no dependency). It gives an env-overridable on-disk DB, an **idempotent upsert keyed by a natural key** (re-ingesting the same logical item replaces it), and typed read-back. `<APP>` / `<app-name>` are the package name, matching `sessions.py`'s convention.

```python
"""Durable structured store: exact records the agent ingests/produces, queried
back by field. Distinct from session memory (transcripts) and long-term memory
(fuzzy recall). SQLite on disk; an "upsert key" makes re-ingest idempotent."""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path


def db_path() -> Path:
    """`~/.<app-name>/store.db`; override with the <APP>_STORE_DB env var
    (tests point it at a temp file so they never touch the real home)."""
    default = Path.home() / f".{__package__.replace('_', '-')}" / "store.db"
    return Path(os.environ.get("<APP>_STORE_DB") or default)


# One generic table keyed by (collection, key). `collection` groups records of a
# kind ("trades", "contacts", …); `key` is the natural id within it; `data` is
# the record as JSON. Graduate to per-kind tables with real columns (below) once
# you filter by many fields.
_SCHEMA = """
CREATE TABLE IF NOT EXISTS records (
    collection TEXT NOT NULL,
    key        TEXT NOT NULL,
    data       TEXT NOT NULL,
    updated    TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (collection, key)
);
"""


def _connect() -> sqlite3.Connection:
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA)
    return conn


def upsert(collection: str, records: list[dict], key: str) -> dict:
    """Insert/replace each record under `record[key]` — so re-ingesting the same
    source is idempotent (no duplicates). Returns counts. One transaction."""
    # Dedupe the batch by key first (last wins, matching upsert semantics) so the
    # add/replace counts stay correct even when a batch repeats a key.
    deduped = {str(r[key]): r for r in records}
    conn = _connect()
    try:
        with conn:
            before = conn.execute(
                "SELECT COUNT(*) FROM records WHERE collection = ?", (collection,)
            ).fetchone()[0]
            conn.executemany(
                "INSERT INTO records (collection, key, data) VALUES (?, ?, ?) "
                "ON CONFLICT(collection, key) DO UPDATE SET "
                "data = excluded.data, updated = datetime('now')",
                [(collection, k, json.dumps(r)) for k, r in deduped.items()],
            )
            after = conn.execute(
                "SELECT COUNT(*) FROM records WHERE collection = ?", (collection,)
            ).fetchone()[0]
    finally:
        conn.close()
    added = after - before
    return {"collection": collection, "written": len(deduped),
            "added": added, "replaced": len(deduped) - added}


def query(collection: str, where=None, limit: int = 100) -> list[dict]:
    """Records in a collection, newest first. `where` is an optional predicate
    over the decoded dict (filtering in Python keeps the schema-less table
    simple; move hot filters into SQL columns when you outgrow it)."""
    if not db_path().exists():
        return []
    conn = _connect()
    try:
        rows = conn.execute(
            "SELECT data FROM records WHERE collection = ? ORDER BY updated DESC, key",
            (collection,),
        ).fetchall()
    finally:
        conn.close()
    out = [json.loads(r["data"]) for r in rows]
    if where is not None:
        out = [r for r in out if where(r)]
    return out[:limit] if limit >= 0 else out


def collections() -> list[dict]:
    """Every collection with its record count (for a /store or status command)."""
    if not db_path().exists():
        return []
    conn = _connect()
    try:
        rows = conn.execute(
            "SELECT collection, COUNT(*) AS n FROM records GROUP BY collection "
            "ORDER BY collection"
        ).fetchall()
    finally:
        conn.close()
    return [{"collection": r["collection"], "count": r["n"]} for r in rows]
```

**When to graduate to typed tables.** The JSON table is right for a handful of collections queried by a key or a simple predicate. The moment you filter/aggregate by several fields (sums, ranges, joins across kinds), give each kind its **own table with real columns** and index the ones you query — same `db_path()`, `_connect()`, idempotent-upsert, and env-override pattern, just typed. Keep the natural-key upsert so re-ingest stays idempotent. (A worked example of the typed form — parser → per-kind tables → read-back tools, with idempotent import keyed by a natural id — ships in `examples/…` agents that import external files.)

## Expose it as tools

The store is only useful if the model can reach it. In every framework a plain typed, docstring'd function becomes a tool (see the framework guide) — add two: one to **ingest**, one to **read back**.

```python
def import_records(path: str) -> str:
    """Parse a local file and store its records so they can be queried later.
    Re-importing the same source replaces its prior rows (idempotent)."""
    from pathlib import Path
    from . import store
    try:
        records = parse(Path(path))            # your parser -> list[dict]
    except FileNotFoundError:
        return f"No file at {path!r}."
    res = store.upsert("items", records, key="id")
    return (f"Imported {res['written']} record(s) into {res['collection']} "
            f"({res['added']} new, {res['replaced']} replaced).")


def query_records(field: str = "", value: str = "", limit: int = 100) -> str:
    """Read stored records back, optionally filtered to field == value."""
    from . import store
    pred = (lambda r: str(r.get(field)) == value) if field else None
    rows = store.query("items", where=pred, limit=int(limit or 100))
    if not rows:
        return "No records found. Import some first, or relax the filter."
    return "\n".join(str(r) for r in rows)
```

**Tell the model the store exists** only when its tools are actually loaded — append a one-line clause to the system prompt listing the ingest/query tools, gated on the tool being present (`if "import_records" in tool_names: prompt += STORE_GUIDANCE`), the same way you'd only mention any optional tool the agent was actually given. An agent built without the store is never told to use it.

## Deterministic ingest command (TUI)

Ingest shouldn't cost a model turn — it's local parsing. Add a slash command that calls the store directly (works in `--fake` mode too). Register it like any other command (see `interface-guide.md` "Console refinements" → built-in commands):

```python
elif cmd == "/import":
    path = os.path.expanduser(os.path.expandvars(arg.strip().strip('"').strip("'")))
    if not path:
        self._line("usage: /import PATH", "dim red"); return
    from .tools import import_records
    for line in import_records(path).splitlines():
        self._line(f"  {line}", "dim")
```

Users can still ingest by asking the agent in plain language (it calls `import_records`); the command is the deterministic, no-model path.

## Boundaries — don't reach for this when

- The data is a **conversation** → `sessions.py` (transcript replay), not the store.
- Recall is **fuzzy / by similarity** ("things like X") → long-term `memory.py`.
- The records live **only for this turn** → keep them in memory; don't persist.
- You need **multi-user isolation** → add a `user`/`account` column (or namespace the `collection`) and scope every query, exactly as `memory.py` scopes by `MEMORY_USER`.

Privacy: this writes real data to disk under the home dir. Say where it lives, honor the env override for tests/throwaway DBs, and don't persist sensitive records speculatively.
