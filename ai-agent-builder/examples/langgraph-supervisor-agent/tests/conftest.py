"""Shared test fixtures."""

import pytest

from langgraph_supervisor_agent.sessions import ENV_VAR
from langgraph_supervisor_agent.auth import ENV_VAR as AUTH_ENV_VAR


@pytest.fixture(autouse=True)
def _isolated_session_store(tmp_path, monkeypatch):
    """Keep session transcripts out of the developer's real home directory.

    A turn logs its transcript when it completes, so any test that drives one
    (the TUI pilot tests especially) would otherwise append to the real
    ``~/.<agent>/sessions`` store. Tests that need their own location just call
    ``monkeypatch.setenv`` again and win.
    """
    monkeypatch.setenv(ENV_VAR, str(tmp_path / "sessions"))


@pytest.fixture(autouse=True)
def _isolated_auth_store(tmp_path, monkeypatch):
    """Point every test at a temp credential store.

    Autouse, deliberately. Without it the suite reads the developer's real
    ``~/.<app-name>/auth.json``: results depend on who is running the tests, and
    a failing assertion prints a live API key into pytest output — and into any
    CI log capturing it. An opt-in fixture is one forgotten decorator away from
    that leak.
    """
    monkeypatch.setenv(AUTH_ENV_VAR, str(tmp_path / "auth.json"))
