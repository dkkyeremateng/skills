"""Shared test fixtures."""

import pytest

from langgraph_supervisor_agent.sessions import ENV_VAR


@pytest.fixture(autouse=True)
def _isolated_session_store(tmp_path, monkeypatch):
    """Keep session transcripts out of the developer's real home directory.

    A turn logs its transcript when it completes, so any test that drives one
    (the TUI pilot tests especially) would otherwise append to the real
    ``~/.<agent>/sessions`` store. Tests that need their own location just call
    ``monkeypatch.setenv`` again and win.
    """
    monkeypatch.setenv(ENV_VAR, str(tmp_path / "sessions"))
