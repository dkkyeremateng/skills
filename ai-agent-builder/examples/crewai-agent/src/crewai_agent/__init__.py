"""CrewAI example agent: two-agent sequential crew (researcher + writer).

Telemetry is disabled up front so importing/running the package never
opens network connections beyond the configured LLM endpoint.
"""

import os

# Opt out of CrewAI telemetry before crewai is imported anywhere.
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
# Suppress CrewAI's one-time first-run trace-collection flow (in crewai 1.15
# this env var gates only that flow). Without it, the very first kickoff on a
# machine prints rich panels to stdout and, on an interactive terminal, blocks
# up to 20s on a consent prompt — which would corrupt headless output and the
# Textual TUI alike.
os.environ.setdefault("CREWAI_TESTING", "true")

__all__ = ["__version__"]
__version__ = "0.1.0"
