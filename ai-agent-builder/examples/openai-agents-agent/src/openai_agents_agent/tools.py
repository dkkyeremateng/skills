"""Demo tools: plain Python functions with docstrings.

`agents.py` wraps these with `function_tool(...)` for `Agent(tools=[...])`; the
SDK turns the type hints into the tool's JSON schema and the docstring into its
description. Kept as plain functions here so they stay directly callable (and
unit-testable).
Replace or extend with your own domain tools.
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
