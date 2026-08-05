# Auth & Login Guide — A Credential Store and `/login`

**The credential store ships in every scaffold** (`auth.py` / `auth.ts`, with
`/login` + `--login`). Every agent needs a model, so every agent needs a way to
say which one and on whose key. You do not add this — you inherit it. Read this
guide to understand the contract before touching it, and for the OAuth section
(the one part that is NOT shipped).

The environment is still the fallback and **must keep working** (see the
OpenAI-compatible env contract in SKILL.md's hard rules). The store sits in front
of it: resolution is **explicit argument → stored credential → `OPENAI_*` env**,
so an agent configured purely through `.env` behaves exactly as it did before the
store existed.

## What it buys

| Need | How |
|---|---|
| One provider, set once | `.env` — untouched, still works |
| Switch provider/model mid-session, no restart | `/login NAME` (TUI) or `--login NAME` (CLI) |
| Several providers stored, one active | `/login` with no argument lists them; selecting one activates it |
| A cheap tier on a different provider | per-tier `active` (`auth.resolve(tier="quick")`) |
| A key that must not sit in a shell-exported file | the store is `0600` and never exported to child processes |
| The provider only issues browser-flow tokens | **OAuth — not shipped**, see the last section |

**OAuth is deliberately not in the scaffolds.** It is provider-specific, roughly
eight times the code, and — see the cost check below — usually buys nothing.
Add it only when a provider issues no API key at all.

**Cost check before you build the OAuth half.** As of 2026 no consumer chat
subscription gives an agent flat-rate inference: Anthropic serves third parties
Haiku only, Google discontinued its Code Assist tiers in June 2026, and ChatGPT
Codex traffic bills as overage. If the user's goal is "use my subscription
instead of paying per token", say so before building — an API key is the working
path. Build the OAuth flow when they want it anyway, and label the limitation in
the provider list so it's visible before signing in, not after.

## The store module

Already in the package as `auth.py` (`auth.ts` on the TypeScript track). Stdlib
only. Reproduced here so the contract is reviewable; the shipped copy derives
`ENV_VAR` from the package name rather than using a `<APP>` placeholder.

```python
"""Credential store: provider endpoints/keys the user sets through `/login`.

Outranks the environment, so switching providers needs no `.env` edit or restart.
Written 0600 and atomically (never a half-file if the process dies mid-write);
never exported to child processes, unlike a shell-sourced `.env`.
"""
from __future__ import annotations

import json
import os
import stat
import tempfile
from pathlib import Path
from typing import Any

ENV_VAR = "<APP>_AUTH_FILE"          # tests point this at a temp file
DEFAULT_SCOPE = "default"            # tiers: "default", "quick", "subagent", ...


def auth_file() -> Path:
    raw = os.environ.get(ENV_VAR)
    if raw:
        return Path(os.path.expandvars(raw)).expanduser()
    return Path.home() / f".{__package__.replace('_', '-')}" / "auth.json"


def load() -> dict[str, Any]:
    """`{"version": 1, "providers": {name: cred}, "active": {tier: name}}`."""
    path = auth_file()
    if not path.exists():
        return {"version": 1, "providers": {}, "active": {}}
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):          # unreadable/corrupt must not kill a turn
        return {"version": 1, "providers": {}, "active": {}}
    data.setdefault("providers", {})
    data.setdefault("active", {})
    return data


def save(data: dict[str, Any]) -> None:
    """Atomic 0600 write: mkstemp in the same dir, chmod, then os.replace."""
    path = auth_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".auth-", suffix=".json")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2)
        os.chmod(tmp, stat.S_IRUSR | stat.S_IWUSR)   # 0600 BEFORE it has the name
        os.replace(tmp, path)                        # atomic on POSIX
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def set_credential(name: str, cred: dict[str, Any], tier: str = DEFAULT_SCOPE) -> None:
    """Store a provider's credential and make it the active one for `tier`."""
    data = load()
    data["providers"][name] = cred
    data["active"][tier] = name
    save(data)


def get(tier: str = DEFAULT_SCOPE) -> dict[str, Any]:
    """The active credential for `tier`, falling back to the default tier."""
    data = load()
    active = data["active"]
    name = active.get(tier) or active.get(DEFAULT_SCOPE)
    return data["providers"].get(name or "", {})


def providers() -> list[str]:
    return sorted(load()["providers"])


def activate(name: str, tier: str = DEFAULT_SCOPE) -> bool:
    """Point a tier at an already-stored provider — no re-login to switch back."""
    data = load()
    if name not in data["providers"]:
        return False
    data["active"][tier] = name
    save(data)
    return True


def forget(name: str) -> bool:
    """Remove a provider and any tier pointing at it."""
    data = load()
    if data["providers"].pop(name, None) is None:
        return False
    data["active"] = {t: n for t, n in data["active"].items() if n != name}
    save(data)
    return True


def resolve_value(raw: str) -> str:
    """`$VAR` reads the environment. `!cmd` runs a command (a `pass`/`op read`
    style secret helper) and is OFF unless <APP>_AUTH_ALLOW_EXEC is set — a config
    file that executes commands is a different trust level from one that stores
    strings, so it is opt-in and never the default."""
    if raw.startswith("$"):
        return os.environ.get(raw[1:], "")
    if raw.startswith("!"):
        if os.environ.get("<APP>_AUTH_ALLOW_EXEC", "").lower() not in ("1", "true", "yes"):
            return ""
        import subprocess
        try:
            return subprocess.run(
                raw[1:], shell=True, capture_output=True, text=True, timeout=30
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    return raw


def redact(text: str) -> str:
    """Mask every stored secret in a string before it reaches a log, an error
    message, or the transcript. Call this on anything user-visible.

    Mask the *expanded* value, not just what the file literally contains. A
    credential written as `$VAR` or `!command` holds no secret to match on, so
    a literal-only version silently protects the plaintext config and leaves
    the indirected one — the form this guide recommends — fully exposed.
    Track values as `resolve()` expands them, and expand `$VAR` here (a free
    env lookup). Never run a `!command` helper from inside redact: it is on the
    error path, and spawning a subprocess there is its own problem.
    """
    out = text
    for secret in _secrets_seen_and_stored():
        if len(secret) > 8:
            out = out.replace(secret, secret[:4] + "…" + secret[-2:])
    return out
```

## Precedence — and the one invariant that matters

Resolution order is **explicit argument → stored credential → environment**. Put
it in exactly one function so it can't drift:

```python
def _credentials(
    tier: str = "default",
    base_url: str | None = None,
    api_key: str | None = None,
) -> tuple[str | None, str | None]:
    """(base_url, api_key). Explicit args win, then the store, then the env."""
    if base_url or api_key:
        return base_url, api_key
    cred = auth.get(tier)
    if cred:
        # PAIRED, deliberately: a stored credential supplies BOTH its endpoint and
        # its key, or neither. Falling back to the env for just one half pairs a
        # stored Anthropic endpoint with OPENAI_API_KEY and produces a 401 whose
        # message names the wrong provider — the single most confusing failure
        # this module can produce.
        #
        # Note `or PLACEHOLDER_KEY`, NOT `or None`, for the key. Returning None
        # does not mean "no key" to a client library — langchain's ChatOpenAI,
        # the OpenAI SDK's default client and the Vercel AI SDK's createOpenAI
        # all read OPENAI_API_KEY from the environment themselves when the key
        # is None/absent, which quietly rebuilds the exact mismatch above. A key
        # that expands to nothing (an unset `$VAR`, a `!cmd` blocked because
        # exec is off) is a *broken* credential, not an absent one: substitute a
        # placeholder so the pair stays intact, and report it through
        # `key_unresolved()` so the user sees the cause instead of a bare 401.
        return (
            auth.resolve_value(cred.get("base_url", "")) or None,
            auth.resolve_value(cred.get("key", "")) or auth.PLACEHOLDER_KEY,
        )
    env_base = os.environ.get("OPENAI_API_BASE") or None
    # Keep the scaffold's contract: a base URL implies a local/proxy server that
    # usually ignores the key, so "dummy" stands in when none is set.
    return env_base, os.environ.get("OPENAI_API_KEY") or ("dummy" if env_base else None)
```

Wire it into the scaffold's `_make_llm` — additively, leaving the env path as the
fallback it already is:

```python
def _make_llm(model: str | None = None, *, tier: str = "default"):
    base_url, api_key = _credentials(tier)
    cred = auth.get(tier)
    model = model or cred.get("model") or os.environ.get("OPENAI_MODEL") or "gpt-4.1-mini"
    return ChatOpenAI(model=model, base_url=base_url, api_key=api_key, ...)
```

`pricing.py` needs the same treatment if the stored provider is billed
differently: have `context_cap`/`rates` consult the credential's model entry
before the built-in table. **Report which source won** — an env var silently
outranking a stored value looks authoritative while doing nothing, and
"configured 1M, showing 256k" is otherwise unanswerable without reading the code:

```python
def explain_context_cap(model: str) -> tuple[int, str]:
    """(window, where it came from) — same resolution as context_cap."""
    if (env := os.environ.get("OPENAI_CONTEXT_WINDOW", "")).isdigit():
        return int(env), "env OPENAI_CONTEXT_WINDOW"
    if (stored := auth.get().get("context_window")):
        return int(stored), "auth.json"
    return context_cap(model), "built-in table"
```

`explain_context_cap` is **additive**: it calls the scaffold's existing
`context_cap` for the table answer. If you instead rewrite `context_cap` to
delegate to `explain_context_cap`, drop the call above first — the two pointing at
each other recurses until the stack blows.

## Surfaces

**CLI** — `--login [PROVIDER]` (bare form lists them), `--logout [PROVIDER]`, and
`--tier` to target a non-default tier. These are model-free early-exit
subcommands: they must not build a graph or need a key. Use `getpass.getpass`
for the secret so it never lands in shell history or a screen recording.

**TUI** — three commands, registered in `_COMMANDS` like any other (see
`interface-guide.md` → built-in commands):

```python
("/login",  "sign in to a model provider (/login NAME, or pick from a list)"),
("/logout", "stop using the current credential (/logout NAME removes it)"),
("/models", "switch model or provider (picker)"),
```

Two rules for the TUI path, both learned the hard way:

- **Run the flow on a worker, never the event loop.** A login waits on a browser
  round-trip or a paste; blocking `on_input_submitted` freezes the whole app.
  `@work(thread=True)` + `call_from_thread` for UI updates, exactly like the turn
  worker.
- **Make the model picker provider-aware.** Offer `(model, label, provider)`
  triples and `activate()` the provider *before* setting the model. A picker that
  lists every configured model as a flat list will happily hand provider A's
  model to provider B and produce `404 model not found`.

Reuse one prompting abstraction for both surfaces so the flow logic isn't written
twice — a small callbacks object (`on_prompt`, `on_secret`, `on_status`,
`on_auth`) that the CLI fills with `input`/`getpass`/`print` and the TUI fills
with modal screens and `_line`.

After a successful login, `/config` should show the active provider and the
resolved model, and the footer should reflect the new model immediately —
otherwise the user cannot tell the login took effect.

**Anything that displays the endpoint resolves it through the same code the
client does.** The scaffolds ship `auth.display_endpoint()` / `displayEndpoint()`
— `display_model`'s twin — and the header, `/config` and every new status surface
go through it. Three rules, each of which has already been broken once:

- **Never read `OPENAI_API_BASE` (or hardcode `https://api.openai.com/v1`) at a
  display site.** A stored credential outranks the environment, so the header
  then prints `api.openai.com` while the turn goes to the credential's gateway —
  it names the one endpoint the request never reaches, which is worse than
  showing nothing. This is a *display* bug with no failing request behind it, so
  nothing catches it except a test asserting `display_endpoint()` equals what
  `resolve()` hands the client.
- **A display path must not expand the key.** Going through `resolve()` to fill a
  header runs the credential's `!command` helper — a subprocess on the UI thread
  on every repaint, `/login`, `/logout` and model switch. Neither the endpoint
  nor the model name depends on the key; the `display_*` pair exists so a render
  cannot touch a secret at all.
- **Repaint whenever the active credential changes.** `/login`, `/logout`,
  `/logout NAME` and the model picker all change what the next turn will use;
  each one calls the single `_refresh_config()` (header + status bar). Without it
  the header keeps describing the provider the user just left.

For a single OpenAI-compatible lane, `auth.DEFAULT_ENDPOINT` is the fallback when
neither the credential nor the env names one. An agent that adds a **second
provider lane** — a native Anthropic/Gemini client rather than a gateway — must
replace that constant with a per-provider lookup keyed on the credential's
`model_provider`, returning that SDK's own default (`https://api.anthropic.com`,
…). Credentials on those lanes routinely pin no `base_url`, and falling back to
OpenAI's URL there is exactly the mislabel above.

## Testing — non-optional

Every scaffold's `tests/conftest.py` already carries this. Never remove it, and
add the equivalent to any new test module that touches credentials:

```python
from <package>.auth import ENV_VAR


@pytest.fixture(autouse=True)
def _isolated_auth_store(tmp_path, monkeypatch):
    """Point every test at a temp credential store.

    Without this the suite reads the developer's real ~/.<app-name>/auth.json:
    tests pass or fail depending on who runs them, and a failing assertion prints
    a live token into pytest output (and into CI logs). This is autouse for that
    reason — an opt-in fixture is one forgotten decorator away from a leak.
    """
    monkeypatch.setenv(ENV_VAR, str(tmp_path / "auth.json"))
```

Then test the behaviours that actually break:

- Explicit arg beats store beats env.
- A stored credential never pairs with a foreign env key (the invariant above) —
  test this with an **unresolvable** key (`"$NOT_SET"`) as well as a populated
  one. Only the unresolvable case exercises the client-library env fallback,
  which is where the invariant actually leaks.
- `save()` produces mode `0600`.
- Logging out of a tier leaves the credential stored (switching back is free).
- A corrupt/unreadable store degrades to "no credentials", never raises.
- `redact()` masks the key in an error string — and is *called* on every
  user-visible seam, not merely defined. A test can assert the function; only a
  grep tells you it is wired in. Test it against a `$VAR` credential too: with
  literal-only masking the assertion passes for a pasted key and fails for the
  indirected one this guide recommends.
- **Nothing on a repaint path expands a secret.** The status bar re-renders on a
  0.1s timer, so routing it through `resolve()` runs a `!command` helper ~10
  times a second on the UI thread — blocking it, and hammering a credential
  manager that may prompt or rate-limit. Give display code a lookup that
  resolves no secrets, and assert the helper never runs across repeated calls.

**A test-only shim can hide a whole broken branch.** In the TypeScript track,
`require()` inside an ESM package (`"type": "module"`) is a `ReferenceError` — but
both the vitest transform and `tsx` inject a `require` shim, so a lazy
`require("node:child_process")` in the `!command` branch passes every in-process
test while `node dist/main.js` silently returns `""` from the surrounding catch.
Import at the top of the module, and when a branch can only fail in the built
artifact, assert on the source or run the build.

**Assert the built request, not the constructor.** For anything touching auth
headers, inspect what the client would actually put on the wire
(`client._build_request(...).headers`). A test that asserts constructor kwargs
passes while the wire format is wrong — that exact mistake hid a real 401 through
a full test run.

## OAuth (only when a provider requires it)

An API key is a string the user pastes. OAuth is a browser round-trip; add it
only for providers that issue nothing else.

Use **authorization code + PKCE** (RFC 7636) with a **loopback redirect**: bind
`127.0.0.1:0`, let the OS pick the port, put the URL in front of the user, and
have a one-shot `HTTPServer` capture `?code=`. Keep a manual paste path for
headless/SSH sessions where no browser can open. Store `{"type": "oauth",
"access", "refresh", "expires"}` and refresh when `expires` is within ~60s.

Four traps worth knowing before you start:

1. **Token endpoints are picky and undocumented.** Some want JSON, some want
   form encoding; some require the `state` echoed back and a `code=true` flag.
   Surface the response *body* on failure — urllib throws away the part that says
   `invalid_grant` or `redirect_uri_mismatch`, leaving a bare
   `HTTP Error 400: Bad Request` that could mean any of a dozen things.
2. **A bearer token is not an API key.** Most SDKs emit their key header whenever
   `api_key` is anything other than `None` — an empty string still emits it — so
   setting an `Authorization` header by hand sends *both* and the wrong one gets
   validated. Find the SDK's real bearer seam (`auth_token=` on the Anthropic
   client, for instance) rather than fighting the header.
3. **Never stub a provider's live token endpoint in tests.** Patch it, or the
   suite hits the real service.
4. **Don't impersonate a first-party client.** Sending another product's system
   prompt or client identifiers to make subscription traffic look native is a
   billing-classifier bypass and a ToS violation. Build the flow honestly and
   surface the provider's actual limits.

## Boundaries — don't reach for this when

- **One user, one key, set once** → `.env` is correct; a store is overhead.
- **A server/multi-user deployment** → this is a single-user file under `$HOME`.
  Use your platform's secret manager and scope per request.
- **The secret belongs to a tool, not the model** (a search API key, a database
  password) → those stay env vars; this module is about *model provider*
  credentials.
- **You want it in the repo** → never. The store lives under `$HOME`, and
  `.env`/`auth.json` belong in `.gitignore`.

Say where the file lives, honor `<APP>_AUTH_FILE` so tests and throwaway configs
never touch the real one, and run `redact()` over anything user-visible.
