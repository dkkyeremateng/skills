"""Demo tools — pure Python, no network. Replace with your own domain tools."""

from datetime import date

from crewai.tools import tool


@tool("Word count")
def word_count(text: str) -> str:
    """Count the number of words in the given text."""
    return f"{len(text.split())} words"


@tool("Current date")
def current_date() -> str:
    """Return today's date in ISO format (YYYY-MM-DD)."""
    return date.today().isoformat()
