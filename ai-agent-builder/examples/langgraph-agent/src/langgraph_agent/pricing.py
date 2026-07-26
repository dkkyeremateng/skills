"""Token pricing and context-window math — one source of truth.

The TUI status bar, the headless usage line, and the OpenTelemetry tracing
layer all read costs from here so a single price table stays consistent.

Prices are USD per 1M tokens (input, output); override either side with
``OPENAI_INPUT_COST_PER_1M`` / ``OPENAI_OUTPUT_COST_PER_1M`` for a custom
gateway. Unknown models return ``None`` (no cost shown) rather than guessing.

Cached input tokens are billed at a fraction of the input rate
(``CACHE_DISCOUNT``); ``tokens_in`` already includes the cached tokens, so
``cost_usd`` discounts the cached portion rather than adding to it.
"""

from __future__ import annotations

import os

# Known context windows (prefix match, first hit wins — so a family's exceptions
# must precede the family key); everything else falls back to 128k.
MODEL_CONTEXT: dict[str, int] = {
    "gpt-4.1": 1_047_576,
    "gpt-4o": 128_000,
    # o1-mini/o1-preview are 128k, not the 200k of the full o1.
    "o1-mini": 128_000,
    "o1-preview": 128_000,
    "o1": 200_000,
    "o3": 200_000,
    "gpt-4-turbo": 128_000,
    "gpt-3.5": 16_385,
}

# USD per 1M tokens (input, output).
MODEL_PRICING: dict[str, tuple[float, float]] = {
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "o3-mini": (1.10, 4.40),
    "o1-mini": (1.10, 4.40),
}

# Cached input tokens bill at this fraction of the input rate (OpenAI charges
# 0.25x for cached prompt reads on the gpt-4.1 family).
CACHE_DISCOUNT = 0.25


def context_cap(model: str) -> int:
    # An explicit window (e.g. for a custom gateway or an unlisted local model)
    # wins over the built-in table, so ctx% is right without editing code.
    override = os.environ.get("OPENAI_CONTEXT_WINDOW")
    if override:
        try:
            n = int(override)
            if n > 0:
                return n
        except ValueError:
            pass
    for name, size in MODEL_CONTEXT.items():
        if model.startswith(name):
            return size
    return 128_000


def context_pct(model: str, tokens_in: int) -> int:
    cap = context_cap(model)
    return min(100, round(tokens_in / cap * 100)) if cap else 0


def _env_rate(var: str) -> float | None:
    """A price override from the environment, or None if unset/non-numeric."""
    raw = os.environ.get(var)
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def rates(model: str) -> tuple[float, float] | None:
    """(input, output) USD per 1M tokens, or None if the model is unknown.

    An env override wins over the built-in table so a custom gateway's pricing
    can be declared without editing code. Each side applies independently: set
    only one var and the other still comes from the table (None when the table
    has no entry for it either, since guessing half a price would mislead).
    """
    table = next((r for name, r in MODEL_PRICING.items() if model.startswith(name)), None)
    ci = _env_rate("OPENAI_INPUT_COST_PER_1M")
    co = _env_rate("OPENAI_OUTPUT_COST_PER_1M")
    if ci is None and co is None:
        return table
    if ci is None:
        ci = table[0] if table else None
    if co is None:
        co = table[1] if table else None
    return None if ci is None or co is None else (ci, co)


def cost_usd(model: str, tok_in: int, tok_out: int, tok_cache: int = 0) -> float | None:
    """Turn cost in USD, discounting the cached portion of the input tokens.

    Returns None when the model has no known/override pricing.
    """
    r = rates(model)
    if r is None:
        return None
    cache = min(tok_cache, tok_in)  # cached tokens are a subset of input
    fresh_in = tok_in - cache
    return (
        fresh_in * r[0] + cache * r[0] * CACHE_DISCOUNT + tok_out * r[1]
    ) / 1_000_000
