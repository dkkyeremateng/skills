/**
 * Credential store: the model provider's endpoint, key, and model name.
 *
 * Sits IN FRONT of the environment, never in place of it. Resolution order is
 * explicit argument -> stored credential -> `OPENAI_*` env vars, so an agent
 * configured purely through `.env` behaves exactly as it did before this module
 * existed, and `/login` becomes the way to switch provider or model without an
 * edit-and-restart cycle.
 *
 * The file is written 0600 and atomically (never a half-file if the process dies
 * mid-write), and unlike a shell-sourced `.env` it is not exported into the
 * environment of every child process this agent spawns.
 *
 * Node stdlib only. Tests point VERCEL_AI_AUTH_FILE at a temp file.
 */
import { execSync } from "node:child_process";
import { chmodSync, mkdirSync, readFileSync, renameSync, statSync, unlinkSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join } from "node:path";

export const ENV_VAR = "VERCEL_AI_AUTH_FILE";
export const EXEC_ENV_VAR = "VERCEL_AI_AUTH_ALLOW_EXEC";

/** Credentials are stored per provider; each model tier points at one of them. */
export const DEFAULT_TIER = "default";

/**
 * Stands in for an active credential whose key resolves to nothing, so that no
 * client silently falls back to OPENAI_API_KEY. See `resolve`.
 */
export const PLACEHOLDER_KEY = "dummy";

/**
 * Where the OpenAI-compatible lane goes when neither a credential nor
 * OPENAI_API_BASE names an endpoint. Displayed, never sent — the SDK holds its
 * own copy. Named once so every display path agrees on what "the default" is. An
 * agent that adds a SECOND provider lane (a native Anthropic/Gemini client, not
 * an OpenAI-compatible gateway) must replace this with a per-provider lookup:
 * showing OpenAI's URL while the request goes to api.anthropic.com names the one
 * endpoint it never reaches.
 */
export const DEFAULT_ENDPOINT = "https://api.openai.com/v1";

export interface Credential {
  type?: string;
  key?: string;
  base_url?: string;
  model?: string;
}

export interface Store {
  version: number;
  providers: Record<string, Credential>;
  active: Record<string, string>;
}

const empty = (): Store => ({ version: 1, providers: {}, active: {} });

export function authFile(): string {
  return process.env[ENV_VAR] || join(homedir(), ".vercel-ai-agent", "auth.json");
}

/** (stat key, parsed store) for the most recent read. See `load`. */
let cache: { key: string; data: Store } | null = null;

/**
 * The whole store. A missing, unreadable, or corrupt file reads as "nothing
 * configured" rather than throwing — a broken store must degrade to the env
 * path, never take a turn down.
 *
 * Cached on (path, mtime, size): `resolve` runs on every model build and status
 * line, so re-parsing the file each time is pure waste. `save` bumps mtime and
 * an outside edit changes mtime or size, so a stale hit would need a
 * same-nanosecond write of identical length. Callers get a copy, since a caller
 * that mutates the store (`setCredential`) and then fails to save it must not
 * leave that edit behind in the cache.
 */
export function load(): Store {
  const path = authFile();
  let key: string;
  try {
    const st = statSync(path, { bigint: true });
    key = `${path}\0${st.mtimeNs}\0${st.size}`;
  } catch {
    return empty();
  }
  if (cache && cache.key === key) return structuredClone(cache.data);
  try {
    const data = JSON.parse(readFileSync(path, "utf8")) as Partial<Store>;
    if (typeof data !== "object" || data === null) return empty();
    const store: Store = {
      version: data.version ?? 1,
      providers: typeof data.providers === "object" && data.providers ? data.providers : {},
      active: typeof data.active === "object" && data.active ? data.active : {},
    };
    cache = { key, data: structuredClone(store) };
    return store;
  } catch {
    return empty();
  }
}

/**
 * Write atomically with 0600 permissions: a temp file in the destination
 * directory (so the rename is same-filesystem, i.e. atomic), chmod before it has
 * its final name, then rename. A crash mid-write leaves the previous store intact.
 */
export function save(data: Store): void {
  cache = null; // the file is about to change; never serve the old parse
  const path = authFile();
  mkdirSync(dirname(path), { recursive: true });
  const tmp = `${path}.${process.pid}.tmp`;
  try {
    writeFileSync(tmp, `${JSON.stringify(data, null, 2)}\n`, { mode: 0o600 });
    chmodSync(tmp, 0o600);
    renameSync(tmp, path);
  } catch (err) {
    try { unlinkSync(tmp); } catch { /* already gone */ }
    throw err;
  }
}

// --- reading -----------------------------------------------------------------

/** The active credential for `tier`, falling back to the default tier, or {}. */
export function get(tier = DEFAULT_TIER): Credential {
  const data = load();
  const name = data.active[tier] || data.active[DEFAULT_TIER];
  return (name && data.providers[name]) || {};
}

export function providers(): string[] {
  return Object.keys(load().providers).sort();
}

/** The provider name serving `tier`, or "" when nothing is signed in. */
export function active(tier = DEFAULT_TIER): string {
  const data = load();
  return data.active[tier] || data.active[DEFAULT_TIER] || "";
}

/**
 * Expand an indirect credential value.
 *
 * - `$VAR`     -> read it from the environment (keeps the secret out of the file)
 * - `!command` -> run it and take stdout (a `pass`/`op read` style helper)
 *
 * `!command` is OFF unless VERCEL_AI_AUTH_ALLOW_EXEC is set: a config file that
 * executes shell commands is a materially different trust level from one that
 * stores strings, so it is opt-in rather than a default anyone inherits.
 */
/**
 * Secrets seen after expansion, so `redact` can mask a value the file only
 * refers to indirectly (`$VAR`, `!command`). A key must be expanded before any
 * request can be made, so by the time a provider echoes it back into an error
 * this holds it. Process-local and never persisted.
 */
const resolvedSecrets = new Set<string>();

function rememberSecret(value: string): void {
  if (value && value.length > 8 && value !== PLACEHOLDER_KEY) resolvedSecrets.add(value);
}

export function resolveValue(raw: string): string {
  if (!raw) return "";
  if (raw.startsWith("$")) return process.env[raw.slice(1)] || "";
  if (raw.startsWith("!")) {
    const on = (process.env[EXEC_ENV_VAR] || "").trim().toLowerCase();
    if (!["1", "true", "yes"].includes(on)) return "";
    try {
      // execSync is imported at the top, not `require`d here: this package is
      // ESM ("type": "module"), where `require` is not defined at all. A lazy
      // require throws a ReferenceError that this very catch would swallow,
      // turning every helper into a silent empty key — and it would not show up
      // in the tests, because the vitest transform does provide a `require`.
      return execSync(raw.slice(1), { encoding: "utf8", timeout: 30_000 }).trim();
    } catch {
      return "";
    }
  }
  return raw;
}

export interface Resolved {
  model: string;
  baseURL?: string;
  apiKey?: string;
}

/**
 * The one place credentials are resolved. Precedence: explicit argument, then
 * the stored credential, then the environment.
 *
 * The endpoint and key come from the SAME source, deliberately. Falling back to
 * the environment for only one half pairs a stored Anthropic endpoint with
 * OPENAI_API_KEY and yields a 401 whose message names the wrong provider — the
 * most confusing failure this module can produce.
 */
/** Expand a credential's key, remembering it so `redact` can mask it. */
function resolvedKey(cred: Credential): string {
  const key = resolveValue(cred.key || "");
  rememberSecret(key);
  return key || PLACEHOLDER_KEY;
}

/**
 * The effective model name, resolving no secrets — for status/display only.
 * Going through `resolve` on a repaint path would expand the key each time,
 * spawning a subprocess for a `!command` helper. The name never depends on it.
 */
export function displayModel(model?: string, tier = DEFAULT_TIER, defaultModel = "gpt-4.1-mini"): string {
  const cred = get(tier);
  return model || cred.model || process.env.OPENAI_MODEL || defaultModel;
}

export function resolve(model?: string, tier = DEFAULT_TIER, defaultModel = "gpt-4.1-mini"): Resolved {
  const cred = get(tier);
  const name = model || cred.model || process.env.OPENAI_MODEL || defaultModel;
  if (Object.keys(cred).length > 0) {
    return {
      model: name,
      baseURL: resolveValue(cred.base_url || "") || undefined,
      // `|| PLACEHOLDER_KEY`, not `|| undefined`: an active credential whose key
      // expands to nothing (an unset $VAR, a blocked !command, a hand-edited
      // entry) must still not borrow the environment's. createOpenAI treats an
      // undefined apiKey as "read OPENAI_API_KEY yourself", which would pair the
      // env key with THIS credential's endpoint — the exact failure the
      // paragraph above rules out. `keyUnresolved` names the cause instead.
      apiKey: resolvedKey(cred),
    };
  }
  const baseURL = process.env.OPENAI_API_BASE || undefined;
  // The scaffold's contract: a base URL implies a proxy/local server that
  // usually ignores the key, so "dummy" stands in when none is set.
  return { model: name, baseURL, apiKey: process.env.OPENAI_API_KEY || (baseURL ? "dummy" : undefined) };
}

/**
 * The endpoint the client would be built against, resolving no key.
 *
 * `displayModel`'s twin, and for the same two reasons. It must agree with
 * `resolve` — a UI that reads OPENAI_API_BASE on its own prints
 * https://api.openai.com/v1 while the turn goes to whatever the stored
 * credential pins, i.e. the one endpoint the request never reaches — and it must
 * not expand the key, since a repaint would spawn a subprocess per `!command`
 * helper. The endpoint never depends on the key.
 *
 * That guarantee covers the *key* only. A credential whose `base_url` is itself
 * a `!command` still expands here, costing one subprocess per repaint —
 * bounded, because this renders on user actions rather than on a timer, but not
 * free. Endpoints are rarely secret; if one has to be, prefer `$VAR` (a free
 * environment lookup) over a helper command.
 */
export function displayEndpoint(tier = DEFAULT_TIER): string {
  const cred = get(tier);
  // The credential's own endpoint, never the environment's: the two halves of
  // the pair travel together (see `resolve`).
  if (Object.keys(cred).length > 0) return resolveValue(cred.base_url || "") || DEFAULT_ENDPOINT;
  return process.env.OPENAI_API_BASE || DEFAULT_ENDPOINT;
}

/**
 * True when a credential is active but its key expands to nothing — usually an
 * unset `$VAR`, or a `!command` helper blocked because VERCEL_AI_AUTH_ALLOW_EXEC
 * is off. `resolve` substitutes PLACEHOLDER_KEY rather than falling through to
 * the environment, so without this the only symptom is an opaque 401.
 */
export function keyUnresolved(tier = DEFAULT_TIER): boolean {
  const cred = get(tier);
  return Object.keys(cred).length > 0 && !resolveValue(cred.key || "");
}

/**
 * Where the effective endpoint came from, for the `/config` command. The
 * endpoint itself comes from `displayEndpoint`, so `/config` and any status line
 * can only differ in the provenance suffix — two independent resolutions would
 * eventually disagree, and then neither can be trusted.
 */
export function endpointLabel(tier = DEFAULT_TIER): string {
  const endpoint = displayEndpoint(tier);
  if (Object.keys(get(tier)).length > 0) {
    const label = `${endpoint}  (auth.json: ${active(tier)})`;
    return keyUnresolved(tier) ? `${label}  [key unresolved — check its $VAR, or sign in again]` : label;
  }
  if (process.env.OPENAI_API_BASE) return `${endpoint}  (env OPENAI_API_BASE)`;
  return `${endpoint}  (default)`;
}

// --- writing -----------------------------------------------------------------

export function setCredential(name: string, cred: Credential, tier = DEFAULT_TIER): void {
  const data = load();
  data.providers[name] = cred;
  data.active[tier] = name;
  save(data);
}

/** Point `tier` at an already-stored provider — switching back costs nothing. */
export function activate(name: string, tier = DEFAULT_TIER): boolean {
  const data = load();
  if (!(name in data.providers)) return false;
  data.active[tier] = name;
  save(data);
  return true;
}

/** Stop using a tier's credential without deleting it (the `/logout` default). */
export function deactivate(tier = DEFAULT_TIER): boolean {
  const data = load();
  if (!(tier in data.active)) return false;
  delete data.active[tier];
  save(data);
  return true;
}

export function forget(name: string): boolean {
  const data = load();
  if (!(name in data.providers)) return false;
  delete data.providers[name];
  data.active = Object.fromEntries(Object.entries(data.active).filter(([, n]) => n !== name));
  save(data);
  return true;
}

// --- safety ------------------------------------------------------------------

/**
 * Mask every stored secret found in `text`. Run this over anything user-visible:
 * provider SDKs echo the key back in some failure modes, and without it the
 * first 401 prints a live credential into the terminal and the transcript.
 */
export function redact(text: string): string {
  const secrets = new Set<string>(resolvedSecrets);
  for (const cred of Object.values(load().providers)) {
    const raw = cred.key;
    if (typeof raw !== "string" || !raw) continue;
    if (raw.startsWith("$")) {
      // Cheap to expand, and worth doing here so a $VAR secret is masked even
      // if nothing has called resolve() yet this process.
      secrets.add(process.env[raw.slice(1)] || "");
    } else if (raw.startsWith("!")) {
      // Never run a helper just to redact — that would spawn a subprocess on an
      // error path. `resolvedSecrets` already holds it if the key was used.
      continue;
    } else {
      secrets.add(raw);
    }
  }
  let out = text;
  // Longest first: a short secret that is a substring of a longer one must not
  // partially mask it and leave the rest readable.
  for (const secret of [...secrets].sort((a, b) => b.length - a.length)) {
    if (secret.length > 8) out = out.split(secret).join(`${secret.slice(0, 4)}…${secret.slice(-2)}`);
  }
  return out;
}
