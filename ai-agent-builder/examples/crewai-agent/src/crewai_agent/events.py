from dataclasses import dataclass


def format_duration(seconds: float, *, precise: bool = True) -> str:
    """Human-readable elapsed time. Under a minute it stays in seconds
    (``"0.4s"``, or ``"3s"`` when ``precise=False`` for live tick timers); at 60s
    and over it switches to minutes + seconds (``"1m 05s"``, ``"2m 34s"``)."""
    if seconds >= 60:
        minutes, secs = divmod(int(seconds), 60)
        return f"{minutes}m {secs:02d}s"
    return f"{seconds:.1f}s" if precise else f"{int(seconds)}s"


@dataclass
class AgentEvent:
    """One UI event. ``kind``/``text`` are the minimal contract every
    interface renders; the structured fields power rich TUIs (collapsible
    tool panels, per-call durations).

    kinds:
      status      app-level line (crew step / task progress)
      reasoning   agent thinking (a plan/thought); rendered in a collapsible 💭 panel
      tool_start  a tool call began (agent, tool, detail=args JSON)
      tool_end    a tool call finished (duration, ok, detail=result snippet)
      token       streamed answer text (unused in fake mode)
      usage       cumulative token counts for the turn (tokens_in/out/cache)
      final       the answer; always the last event of a successful run
      error       fatal; always the last event of a failed run
    """

    kind: str
    text: str
    agent: str = ""      # emitting agent's role ("Senior Research Analyst", …)
    tool: str = ""       # tool name for tool_* events
    detail: str = ""     # args JSON (tool_start) / result snippet (tool_end)
    duration: float = 0.0
    ok: bool = True
    call_id: str = ""    # pairs tool_start with tool_end
    depth: int = 0       # indent hint (always 0: crew agents run at top level)
    tokens_in: int = 0   # prompt tokens for the turn (usage events)
    tokens_out: int = 0  # completion tokens for the turn (usage events)
    tokens_cache: int = 0  # cached prompt tokens (when the provider reports it)
