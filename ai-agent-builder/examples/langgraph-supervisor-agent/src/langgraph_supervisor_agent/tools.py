"""Tools, owned by role.

Tool separation is what forces delegation (prompting-guide.md §3): only the
**researcher** gets ``web_search``; the supervisor and writer get no tools, so
the supervisor structurally cannot do research itself and must delegate.

``web_search`` here is a stub returning canned results so the example runs
offline. Replace it with a real search (Tavily, Brave, SerpAPI, an MCP search
server) for production — keep the signature and docstring.
"""

from langchain_core.tools import tool

_CANNED = {
    "acme": "ACME Corp was founded in 1987; 2025 revenue was $4.2B.",
}


@tool
def web_search(query: str) -> str:
    """Search the web for the query and return the most relevant facts as text."""
    key = next((k for k in _CANNED if k in query.lower()), None)
    return _CANNED[key] if key else f"No high-confidence results for {query!r}."


# The researcher's tool list. Supervisor and writer are intentionally tool-free.
RESEARCHER_TOOLS = [web_search]
