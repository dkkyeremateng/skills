"""Microsoft Agent Framework single-agent scaffold."""

from .adapter import run_turn
from .events import AgentEvent

__all__ = ["AgentEvent", "ask", "run_turn"]


async def ask(message: str, session_id: str = "default", fake: bool = False) -> str:
    """Library facade: run one turn and return the final answer."""
    async for ev in run_turn(message, session_id, fake=fake):
        if ev.kind == "final":
            return ev.text
        if ev.kind == "error":
            raise RuntimeError(ev.text)
    raise RuntimeError("stream ended without final event")
