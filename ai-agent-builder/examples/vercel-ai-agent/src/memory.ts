/**
 * Optional long-term (cross-session) memory. No-op unless MEMORY_BACKEND is set.
 * TS port of the Python scaffolds' memory.py.
 *
 * Session memory (the running conversation) already lives in the adapter. This
 * persists memory *across* sessions, scoped by a stable user key (MEMORY_USER,
 * default "default") rather than the per-conversation session id.
 *
 *   unset / ""  -> null (session-only; hermetic default for --fake and tests)
 *   "local"     -> a zero-dependency JSONL keyword store under MEMORY_DIR
 *                  (default ~/.agent-builder/memory), one file per user
 *   "mem0"      -> wire an external layer here (see references/memory-guide.md)
 *
 * The adapter recalls before a turn and injects the hits into the prompt, then
 * remembers the exchange after the answer. Cautions (write policy, PII, user
 * scoping): memory-guide.md.
 */
import { appendFileSync, existsSync, mkdirSync, readFileSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join } from "node:path";

export interface Memory {
  recall(query: string, k?: number): string[];
  remember(userMsg: string, answer: string): void;
}

function terms(text: string): Set<string> {
  return new Set((text.toLowerCase().match(/[a-z0-9]+/g) ?? []).filter((w) => w.length > 2));
}

class LocalMemory implements Memory {
  private file: string;

  constructor(root: string, user: string) {
    this.file = join(root, `${user.replace(/[^A-Za-z0-9_.-]/g, "_")}.jsonl`);
  }

  remember(userMsg: string, answer: string): void {
    mkdirSync(dirname(this.file), { recursive: true });
    const fact = `User asked: ${userMsg.trim()} — answer: ${answer.trim()}`;
    appendFileSync(this.file, `${JSON.stringify({ text: fact })}\n`);
  }

  recall(query: string, k = 3): string[] {
    if (!existsSync(this.file)) return [];
    // Skip malformed lines (a truncated write, a hand-edited file) rather than
    // letting one bad record break recall for every later turn.
    const facts: string[] = [];
    for (const line of readFileSync(this.file, "utf8").split("\n")) {
      if (!line.trim()) continue;
      try {
        const text = (JSON.parse(line) as { text?: unknown }).text;
        if (typeof text === "string" && text.trim()) facts.push(text);
      } catch {
        /* not JSON → ignore this record */
      }
    }
    const q = terms(query);
    return facts
      .map((t) => ({ t, score: [...terms(t)].filter((w) => q.has(w)).length }))
      .filter((x) => x.score > 0)
      .sort((a, b) => b.score - a.score)
      .slice(0, k)
      .map((x) => x.t);
  }
}

/** Expand a leading `~` / `~/` to the home dir (Node doesn't do it), so a
 * MEMORY_DIR like "~/.foo" resolves to the home dir instead of a literal "~"
 * folder under the CWD. */
export function expandHome(p: string): string {
  // Expand $VAR / ${VAR} first (parity with Python's expandvars), then a leading
  // ~ — so MEMORY_DIR="$HOME/.foo" and "~/.foo" both resolve like the Python
  // scaffolds instead of being used literally.
  p = p.replace(/\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)/g,
    (m, a, b) => process.env[a ?? b] ?? m);
  if (p === "~") return homedir();
  if (p.startsWith("~/") || p.startsWith("~\\")) return join(homedir(), p.slice(2));
  return p;
}

export function getMemory(): Memory | null {
  const backend = (process.env.MEMORY_BACKEND ?? "").toLowerCase();
  if (!backend) return null;
  const user = process.env.MEMORY_USER || "default";
  if (backend === "local") {
    const root = process.env.MEMORY_DIR
      ? expandHome(process.env.MEMORY_DIR)
      : join(homedir(), ".agent-builder", "memory");
    return new LocalMemory(root, user);
  }
  return null; // "mem0" and friends: wire an external layer here (memory-guide.md)
}

export function inject(memories: string[], userMsg: string): string {
  if (memories.length === 0) return userMsg;
  const block = memories.map((m) => `- ${m}`).join("\n");
  return `Relevant memory from earlier conversations:\n${block}\n\n${userMsg}`;
}
