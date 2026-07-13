"""Demo tools: plain typed, docstring'd Python functions. No network access.

Replace or extend these with your own domain tools; any function with type
hints and a docstring is picked up as a LangChain tool automatically.
"""

from datetime import date


def word_count(text: str) -> int:
    """Count the number of words in the given text."""
    return len(text.split())


def current_date() -> str:
    """Return today's date in ISO format (YYYY-MM-DD)."""
    return date.today().isoformat()


def think(thought: str) -> str:
    """Record a private reasoning step BEFORE acting — your plan or how you're
    weighing the request. This is a scratchpad: it does not call anything or
    change state. Think out loud here so your reasoning is deliberate and visible
    (it renders as a 💭 panel in the TUI).
    """
    return "noted."


# The demo tools the agent always has. `think` is added separately (only when
# reasoning is enabled) — see graph.build_graph(think=...).
TOOLS = [word_count, current_date]
