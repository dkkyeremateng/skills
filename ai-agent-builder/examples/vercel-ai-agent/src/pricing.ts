/**
 * Token pricing and context-window math — one source of truth for the REPL
 * status line and the headless usage line. Port of the Python scaffolds'
 * pricing.py.
 *
 * Prices are USD per 1M tokens (input, output); override with
 * OPENAI_INPUT_COST_PER_1M / OPENAI_OUTPUT_COST_PER_1M for a custom gateway.
 * Unknown models return null (no cost shown) rather than guessing. Cached input
 * tokens bill at CACHE_DISCOUNT of the input rate; tokensIn already includes the
 * cached tokens, so the cached portion is discounted rather than added.
 */
const MODEL_CONTEXT: Record<string, number> = {
  "gpt-4.1": 1_047_576,
  "gpt-4o": 128_000,
  o1: 200_000,
  o3: 200_000,
  "gpt-4-turbo": 128_000,
  "gpt-3.5": 16_385,
};

const MODEL_PRICING: Record<string, [number, number]> = {
  "gpt-4.1-mini": [0.4, 1.6],
  "gpt-4.1-nano": [0.1, 0.4],
  "gpt-4.1": [2.0, 8.0],
  "gpt-4o-mini": [0.15, 0.6],
  "gpt-4o": [2.5, 10.0],
  "o3-mini": [1.1, 4.4],
  "o1-mini": [1.1, 4.4],
};

const CACHE_DISCOUNT = 0.25;

export function contextCap(model?: string): number {
  const override = Number(process.env.OPENAI_CONTEXT_WINDOW);
  if (Number.isInteger(override) && override > 0) return override;
  if (model) {
    for (const [name, size] of Object.entries(MODEL_CONTEXT)) {
      if (model.startsWith(name)) return size;
    }
  }
  return 128_000;
}

export function contextPct(model: string, tokensIn: number): number {
  const cap = contextCap(model);
  return cap ? Math.min(100, Math.round((tokensIn / cap) * 100)) : 0;
}

function envRate(raw: string | undefined): number | null {
  if (!raw) return null;
  const v = Number(raw);
  return Number.isFinite(v) ? v : null;
}

function rates(model: string): [number, number] | null {
  let table: [number, number] | null = null;
  for (const [name, r] of Object.entries(MODEL_PRICING)) {
    if (model.startsWith(name)) {
      table = r;
      break;
    }
  }
  // Either override applies on its own; the missing side falls back to the table
  // (and stays unpriced if the model is unknown, rather than guessing).
  const ci = envRate(process.env.OPENAI_INPUT_COST_PER_1M);
  const co = envRate(process.env.OPENAI_OUTPUT_COST_PER_1M);
  if (ci === null && co === null) return table;
  const input = ci ?? table?.[0];
  const output = co ?? table?.[1];
  if (input === undefined || output === undefined) return null;
  return [input, output];
}

export function costUsd(model: string, tokIn: number, tokOut: number, tokCache = 0): number | null {
  const r = rates(model);
  if (r === null) return null;
  const cache = Math.min(tokCache, tokIn);
  const freshIn = tokIn - cache;
  return (freshIn * r[0] + cache * r[0] * CACHE_DISCOUNT + tokOut * r[1]) / 1_000_000;
}
