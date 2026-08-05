"""Credential store: the model provider's endpoint, key, and model name.

Sits IN FRONT of the environment, never in place of it. Resolution order is
explicit argument -> stored credential -> `OPENAI_*` env vars, so an agent
configured purely through `.env` behaves exactly as it did before this module
existed, and `/login` becomes the way to switch provider or model without an
edit-and-restart cycle.

The file is written 0600 and atomically (never a half-file if the process dies
mid-write), and unlike a shell-sourced `.env` it is not exported into the
environment of every child process this agent spawns.

Stdlib only. Tests point `<ENV_VAR>` at a temp file — see tests/conftest.py.
"""

from __future__ import annotations

import copy
import json
import os
import stat
import tempfile
from pathlib import Path
from typing import Any

#: Env var that relocates the store (tests, throwaway configs, multi-profile use).
ENV_VAR = f"{__package__.replace('-', '_').upper()}_AUTH_FILE"
#: Env var that opts into `!command` secret helpers (see `resolve_value`).
EXEC_ENV_VAR = f"{__package__.replace('-', '_').upper()}_AUTH_ALLOW_EXEC"

#: Credentials are stored per provider; each model tier points at one of them.
#: Extra tiers ("quick", "subagent", ...) let a cheap model run on a different
#: provider than the main one; unset tiers fall back to this one.
DEFAULT_TIER = "default"

#: Stands in for an active credential whose key resolves to nothing, so that no
#: client silently falls back to `OPENAI_API_KEY`. See `resolve`.
PLACEHOLDER_KEY = "dummy"

#: Where the OpenAI-compatible lane goes when neither a credential nor
#: `OPENAI_API_BASE` names an endpoint. Displayed, never sent — the SDK holds its
#: own copy. Named once so the header, `/config` and any new display path cannot
#: disagree about what "the default" is. An agent that adds a SECOND provider
#: lane (a native Anthropic/Gemini client, not an OpenAI-compatible gateway) must
#: replace this with a per-provider lookup: showing OpenAI's URL while the
#: request goes to `api.anthropic.com` names the one endpoint it never reaches.
DEFAULT_ENDPOINT = "https://api.openai.com/v1"

#: (stat key, parsed store) for the most recent read. See `load`.
_CACHE: tuple[tuple[str, int, int], dict[str, Any]] | None = None

#: Secrets seen after expansion, so `redact` can mask a value the file only
#: refers to indirectly (`$VAR`, `!command`). Populated by `resolve`; a key must
#: be expanded before any request can be made, so by the time a provider echoes
#: it back into an error this holds it. Process-local and never persisted.
_RESOLVED_SECRETS: set[str] = set()


def _remember_secret(value: str) -> None:
    """Track an expanded secret for later redaction (ignores short sentinels)."""
    if value and len(value) > 8 and value != PLACEHOLDER_KEY:
        _RESOLVED_SECRETS.add(value)


def _blank() -> dict[str, Any]:
    return {"version": 1, "providers": {}, "active": {}}


def auth_file() -> Path:
    """`~/.<app-name>/auth.json`, or wherever `<APP>_AUTH_FILE` points."""
    raw = os.environ.get(ENV_VAR)
    if raw:
        return Path(os.path.expandvars(raw)).expanduser()
    return Path.home() / f".{__package__.replace('_', '-')}" / "auth.json"


def load() -> dict[str, Any]:
    """The whole store: `{"version", "providers": {name: cred}, "active": {tier: name}}`.

    A missing, unreadable, or corrupt file reads as "nothing configured" rather
    than raising — a broken store must degrade to the env path, never take a
    turn down.

    Cached on (path, mtime, size). `resolve` sits on the TUI's render path, so
    re-reading and re-parsing the file for every status-bar repaint is pure
    waste; `save` bumps mtime and an outside edit changes mtime or size, so a
    stale hit would need a same-nanosecond write of identical length. Callers
    get a copy — they are free to mutate what they get back (`set_credential`
    does), and a `save` that then fails must not leave that edit in the cache.
    """
    global _CACHE

    path = auth_file()
    try:
        st = path.stat()
    except OSError:
        return _blank()
    key = (str(path), st.st_mtime_ns, st.st_size)
    if _CACHE is not None and _CACHE[0] == key:
        return copy.deepcopy(_CACHE[1])
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return _blank()
    if not isinstance(data, dict):
        return _blank()
    data.setdefault("version", 1)
    if not isinstance(data.get("providers"), dict):
        data["providers"] = {}
    if not isinstance(data.get("active"), dict):
        data["active"] = {}
    _CACHE = (key, copy.deepcopy(data))
    return data


def save(data: dict[str, Any]) -> None:
    """Write the store atomically with 0600 permissions.

    mkstemp in the destination directory (so `os.replace` is a same-filesystem
    rename, i.e. atomic), chmod before the file has its final name, then replace.
    A crash mid-write leaves the previous store intact.
    """
    global _CACHE

    _CACHE = None  # the file is about to change; never serve the old parse
    path = auth_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".auth-", suffix=".json")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
        os.chmod(tmp, stat.S_IRUSR | stat.S_IWUSR)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


# --- reading -----------------------------------------------------------------


def get(tier: str = DEFAULT_TIER) -> dict[str, Any]:
    """The active credential for `tier`, falling back to the default tier, or {}."""
    data = load()
    name = data["active"].get(tier) or data["active"].get(DEFAULT_TIER)
    cred = data["providers"].get(name or "")
    return cred if isinstance(cred, dict) else {}


def providers() -> list[str]:
    """Every stored provider name, sorted."""
    return sorted(load()["providers"])


def active(tier: str = DEFAULT_TIER) -> str:
    """The provider name serving `tier`, or "" when nothing is signed in."""
    data = load()
    return data["active"].get(tier) or data["active"].get(DEFAULT_TIER) or ""


def resolve_value(raw: str) -> str:
    """Expand an indirect credential value.

    - `$VAR`     -> read it from the environment (keeps the secret out of the file)
    - `!command` -> run it and take stdout (a `pass`/`op read` style helper)
    - anything else is returned as-is.

    `!command` is OFF unless `<APP>_AUTH_ALLOW_EXEC` is set: a config file that
    executes shell commands is a materially different trust level from one that
    stores strings, so it is opt-in rather than a default anyone inherits.
    """
    if not raw:
        return ""
    if raw.startswith("$"):
        return os.environ.get(raw[1:], "")
    if raw.startswith("!"):
        if os.environ.get(EXEC_ENV_VAR, "").strip().lower() not in ("1", "true", "yes"):
            return ""
        import subprocess

        try:
            out = subprocess.run(
                raw[1:], shell=True, capture_output=True, text=True, timeout=30
            )
            return out.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    return raw


def resolve(
    model: str | None = None,
    *,
    tier: str = DEFAULT_TIER,
    default_model: str = "gpt-4.1-mini",
) -> tuple[str, str | None, str | None]:
    """`(model, base_url, api_key)` — the one place credentials are resolved.

    Precedence: an explicit argument, then the stored credential, then the
    environment. Every framework's model constructor calls this, so the order can
    never drift between them.

    The endpoint and key come from the SAME source, deliberately. Falling back to
    the environment for only one half pairs a stored Anthropic endpoint with
    `OPENAI_API_KEY` and yields a 401 whose message names the wrong provider —
    the most confusing failure this module can produce. A stored credential
    supplies both or neither.
    """
    cred = get(tier)
    name = (
        model
        or (cred.get("model") if isinstance(cred.get("model"), str) else "")
        or os.environ.get("OPENAI_MODEL")
        or default_model
    )
    if cred:
        return (
            name,
            resolve_value(str(cred.get("base_url", ""))) or None,
            # `or PLACEHOLDER_KEY`, not `or None`: an active credential whose key
            # expands to nothing (an unset `$VAR`, a blocked `!command`, a
            # hand-edited entry) must still not borrow the environment's. Every
            # client library treats a None/absent key as "read OPENAI_API_KEY
            # yourself" — langchain, the OpenAI SDK and the Vercel AI SDK all do
            # — which would pair the env key with THIS credential's endpoint,
            # the exact failure the paragraph above rules out. The placeholder
            # keeps the pair intact and `key_unresolved` names the cause.
            _resolved_key(cred),
        )
    env_base = os.environ.get("OPENAI_API_BASE") or None
    # The scaffold's contract: a base URL implies a proxy/local server that
    # usually ignores the key, so "dummy" stands in when none is set.
    return name, env_base, os.environ.get("OPENAI_API_KEY") or ("dummy" if env_base else None)


def _resolved_key(cred: dict[str, Any]) -> str:
    """Expand a credential's key, remembering it so `redact` can mask it."""
    key = resolve_value(str(cred.get("key", "")))
    _remember_secret(key)
    return key or PLACEHOLDER_KEY


def display_model(
    model: str | None = None,
    *,
    tier: str = DEFAULT_TIER,
    default_model: str = "gpt-4.1-mini",
) -> str:
    """The effective model name, resolving no secrets.

    Same precedence as `resolve`, but for display only. The status bar repaints
    on a 0.1s timer, and going through `resolve` there would expand the key on
    every repaint — spawning a subprocess ~10x a second for a `!command` helper,
    on the UI thread. The name never depends on the key, so don't touch it.
    """
    cred = get(tier)
    stored = cred.get("model") if isinstance(cred.get("model"), str) else ""
    return model or stored or os.environ.get("OPENAI_MODEL") or default_model


def display_endpoint(tier: str = DEFAULT_TIER) -> str:
    """The endpoint the client would be built against, resolving no key.

    `display_model`'s twin, and for the same two reasons. It must agree with
    `resolve` — an interface that reads `OPENAI_API_BASE` on its own prints
    `https://api.openai.com/v1` while the turn goes to whatever the stored
    credential pins, i.e. the one endpoint the request never reaches — and it
    must not expand the key, because the header repaints on every `/login`,
    `/logout` and model switch and a `!command` helper would spawn a subprocess
    on the UI thread each time. The endpoint never depends on the key.

    That guarantee covers the *key* only. A credential whose `base_url` is
    itself a `!command` still expands here, costing one subprocess per repaint —
    bounded, because this renders on user actions rather than on the status
    bar's 0.1s timer, but not free. Endpoints are rarely secret; if one has to
    be, prefer `$VAR` (a free environment lookup) over a helper command.

    Bare (no `(auth.json: …)` provenance) so it fits a one-line header;
    `endpoint_label` wraps it for `/config`, where naming the winner is the point.
    """
    cred = get(tier)
    if cred:
        # The credential's own endpoint, never the environment's: the two halves
        # of the pair travel together (see `resolve`). An empty `base_url` means
        # the credential accepts the lane's default.
        return resolve_value(str(cred.get("base_url", ""))) or DEFAULT_ENDPOINT
    return os.environ.get("OPENAI_API_BASE") or DEFAULT_ENDPOINT


def key_unresolved(tier: str = DEFAULT_TIER) -> bool:
    """True when a credential is active but its key expands to nothing.

    Usually a `$VAR` that is not set, or a `!command` helper blocked because
    `<APP>_AUTH_ALLOW_EXEC` is off. `resolve` substitutes `PLACEHOLDER_KEY`
    rather than falling through to the environment, so without this the only
    symptom is an opaque 401 from the provider.
    """
    cred = get(tier)
    return bool(cred) and not resolve_value(str(cred.get("key", "")))


def endpoint_label(tier: str = DEFAULT_TIER) -> str:
    """Where the effective endpoint came from, for `/config`.

    A stored value silently outranking an env var (or the reverse) looks
    authoritative while doing nothing; naming the winner makes that visible.

    The endpoint itself comes from `display_endpoint`, so `/config` and the
    header can only ever differ in the provenance suffix — two independent
    resolutions would eventually disagree, and then neither can be trusted.
    """
    endpoint = display_endpoint(tier)
    if get(tier):
        label = f"{endpoint}  (auth.json: {active(tier)})"
        if key_unresolved(tier):
            label += "  [key unresolved — check its $VAR, or sign in again]"
        return label
    if os.environ.get("OPENAI_API_BASE"):
        return f"{endpoint}  (env OPENAI_API_BASE)"
    return f"{endpoint}  (default)"


# --- writing -----------------------------------------------------------------


def set_credential(
    name: str, cred: dict[str, Any], tier: str = DEFAULT_TIER
) -> None:
    """Store a provider's credential and make it active for `tier`."""
    data = load()
    data["providers"][name] = cred
    data["active"][tier] = name
    save(data)


def activate(name: str, tier: str = DEFAULT_TIER) -> bool:
    """Point `tier` at an already-stored provider. False if it isn't stored.

    Switching back to a provider you logged out of costs nothing — the
    credential is still there.
    """
    data = load()
    if name not in data["providers"]:
        return False
    data["active"][tier] = name
    save(data)
    return True


def deactivate(tier: str = DEFAULT_TIER) -> bool:
    """Stop using `tier`'s credential without deleting it (the `/logout` default)."""
    data = load()
    if data["active"].pop(tier, None) is None:
        return False
    save(data)
    return True


def forget(name: str) -> bool:
    """Delete a provider's credential and any tier pointing at it."""
    data = load()
    if data["providers"].pop(name, None) is None:
        return False
    data["active"] = {t: n for t, n in data["active"].items() if n != name}
    save(data)
    return True


# --- safety ------------------------------------------------------------------


def redact(text: str) -> str:
    """Mask every stored secret found in `text`.

    Run this over anything user-visible — an error message, a status line, a
    transcript entry. Provider SDKs echo the key back in some failure modes, and
    without this the first 401 prints a live credential into the terminal, the
    session transcript, and any CI log capturing it.
    """
    secrets: set[str] = set(_RESOLVED_SECRETS)
    for cred in load()["providers"].values():
        if not isinstance(cred, dict):
            continue
        for field in ("key", "access", "refresh"):
            raw = cred.get(field)
            if not isinstance(raw, str) or not raw:
                continue
            if raw.startswith("$"):
                # Cheap to expand, and worth doing here so a $VAR secret is
                # masked even if nothing has called resolve() yet this process.
                secrets.add(os.environ.get(raw[1:], ""))
            elif raw.startswith("!"):
                # Never run a helper just to redact — that would spawn a
                # subprocess on an error path. `_RESOLVED_SECRETS` already holds
                # it if the key was ever used.
                continue
            else:
                secrets.add(raw)
    out = text
    # Longest first: a short secret that is a substring of a longer one must not
    # partially mask it and leave the rest readable.
    for secret in sorted(secrets, key=len, reverse=True):
        if len(secret) > 8:
            out = out.replace(secret, f"{secret[:4]}…{secret[-2:]}")
    return out
