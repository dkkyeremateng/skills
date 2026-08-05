"""Credential store: precedence, permissions, and the pairing invariant.

Offline — no network, no key. The autouse fixture in conftest.py keeps every one
of these off the developer's real store.
"""

import stat

from langgraph_supervisor_agent import auth


def test_empty_store_reads_as_nothing_configured():
    assert auth.load()["providers"] == {}
    assert auth.providers() == []
    assert auth.active() == ""


def test_stored_file_is_0600():
    auth.set_credential("p", {"type": "api_key", "key": "sk-abcdefghij"})
    mode = stat.S_IMODE(auth.auth_file().stat().st_mode)
    assert mode == 0o600, f"credential file is {oct(mode)}, expected 0o600"


def test_precedence_explicit_then_store_then_env(monkeypatch):
    monkeypatch.setenv("OPENAI_API_BASE", "https://env/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-ENV")
    monkeypatch.setenv("OPENAI_MODEL", "env-model")

    # env only
    assert auth.resolve() == ("env-model", "https://env/v1", "sk-ENV")

    # store outranks env
    auth.set_credential("p", {
        "type": "api_key", "key": "sk-STORED",
        "base_url": "https://stored/v1", "model": "stored-model",
    })
    assert auth.resolve() == ("stored-model", "https://stored/v1", "sk-STORED")

    # explicit model arg outranks both, keeping the stored endpoint/key
    assert auth.resolve("explicit-model")[0] == "explicit-model"


def test_stored_credential_never_pairs_with_a_foreign_env_key(monkeypatch):
    """The invariant: endpoint and key come from the SAME source.

    Borrowing the env endpoint for a stored key produces a 401 whose message
    names the wrong provider — the most confusing failure this module can cause.
    """
    monkeypatch.setenv("OPENAI_API_BASE", "https://env/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-ENV")
    auth.set_credential("p", {"type": "api_key", "key": "sk-STORED"})  # no base_url

    _model, base_url, api_key = auth.resolve()
    assert base_url is None, "stored credential borrowed the env endpoint"
    assert api_key == "sk-STORED"


def test_dummy_key_contract_survives_on_the_env_path(monkeypatch):
    """A base URL with no key still yields "dummy" — local servers ignore it."""
    monkeypatch.setenv("OPENAI_API_BASE", "http://localhost:11434/v1")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert auth.resolve()[2] == "dummy"


def test_logout_keeps_the_credential_but_delete_removes_it():
    auth.set_credential("p", {"type": "api_key", "key": "sk-abcdefghij"})
    assert auth.deactivate() is True
    assert auth.active() == "" and auth.providers() == ["p"]  # still stored
    assert auth.activate("p") is True and auth.active() == "p"  # free to switch back
    assert auth.forget("p") is True and auth.providers() == []


def test_corrupt_store_degrades_instead_of_raising(monkeypatch):
    auth.set_credential("p", {"type": "api_key", "key": "sk-abcdefghij"})
    auth.auth_file().write_text("{ not json")
    assert auth.load()["providers"] == {}
    monkeypatch.setenv("OPENAI_API_KEY", "sk-ENV")
    assert auth.resolve()[2] == "sk-ENV", "a broken store must fall through to env"


def test_redact_masks_the_key_in_an_error_string():
    auth.set_credential("p", {"type": "api_key", "key": "sk-supersecret-value"})
    out = auth.redact("AuthenticationError: bad key sk-supersecret-value")
    assert "sk-supersecret-value" not in out
    assert "sk-s" in out and out.endswith("ue")


def test_command_indirection_is_off_unless_opted_in(monkeypatch):
    """`!cmd` executes; that is a different trust level, so it is opt-in."""
    monkeypatch.delenv(auth.EXEC_ENV_VAR, raising=False)
    assert auth.resolve_value("!echo leaked") == ""
    monkeypatch.setenv(auth.EXEC_ENV_VAR, "1")
    assert auth.resolve_value("!echo allowed") == "allowed"


def test_env_indirection_keeps_the_secret_out_of_the_file(monkeypatch):
    monkeypatch.setenv("MY_PROVIDER_KEY", "sk-from-env")
    auth.set_credential("p", {"type": "api_key", "key": "$MY_PROVIDER_KEY"})
    assert "sk-from-env" not in auth.auth_file().read_text()
    assert auth.resolve()[2] == "sk-from-env"


def test_unresolved_stored_key_never_borrows_the_env_key(monkeypatch):
    """A stored credential whose key expands to nothing must not fall back.

    Returning None here would let langchain, the OpenAI SDK and the Vercel AI
    SDK each read ``OPENAI_API_KEY`` themselves and pair it with the *stored*
    endpoint — the wrong-provider 401 the pairing invariant exists to prevent.
    """
    monkeypatch.setenv("OPENAI_API_KEY", "sk-ENV")
    monkeypatch.delenv("MY_MISSING_KEY", raising=False)
    auth.set_credential("anthropic", {
        "type": "api_key", "key": "$MY_MISSING_KEY",
        "base_url": "https://api.anthropic.com/v1",
    })

    _model, base_url, api_key = auth.resolve()
    assert base_url == "https://api.anthropic.com/v1"
    assert api_key != "sk-ENV", "stored endpoint borrowed the env key"
    assert api_key == auth.PLACEHOLDER_KEY
    # and the cause is named rather than arriving as an opaque 401
    assert auth.key_unresolved() is True
    assert "key unresolved" in auth.endpoint_label()


def test_a_blocked_command_helper_counts_as_unresolved(monkeypatch):
    """`!cmd` with exec off resolves to "" — same trap, same guard."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-ENV")
    monkeypatch.delenv(auth.EXEC_ENV_VAR, raising=False)
    auth.set_credential("p", {"type": "api_key", "key": "!echo sk-secret"})
    assert auth.resolve()[2] == auth.PLACEHOLDER_KEY
    assert auth.key_unresolved() is True


def test_a_resolved_key_is_not_flagged():
    auth.set_credential("p", {"type": "api_key", "key": "sk-abcdefghij"})
    assert auth.key_unresolved() is False
    assert "key unresolved" not in auth.endpoint_label()


def test_the_load_cache_never_serves_a_stale_store():
    """Back-to-back writes land inside one mtime tick on a coarse clock."""
    for i in range(5):
        auth.set_credential(f"p{i}", {"type": "api_key", "key": f"sk-{i}bcdefghij"})
        assert auth.active() == f"p{i}"
        assert auth.resolve()[2] == f"sk-{i}bcdefghij"
    auth.forget("p4")
    assert "p4" not in auth.providers()
    auth.auth_file().unlink()
    assert auth.providers() == [], "a deleted store must not read from cache"


def test_load_hands_back_a_copy_so_a_caller_cannot_poison_the_cache():
    auth.set_credential("p", {"type": "api_key", "key": "sk-abcdefghij"})
    data = auth.load()
    data["providers"]["injected"] = {"key": "sk-nope"}
    assert auth.providers() == ["p"]


def test_redact_masks_a_secret_reached_through_a_var(monkeypatch):
    """`$VAR` indirection is the pattern the guide recommends, so it must not be
    the one redaction misses — masking only literals would leave the safer
    configuration with the weaker leak protection."""
    monkeypatch.setenv("PROVIDER_TOKEN", "sk-live-INDIRECT-9999")
    auth.set_credential("acme", {"base_url": "https://acme.test/v1", "key": "$PROVIDER_TOKEN"})
    leaked = "401 unauthorized: key sk-live-INDIRECT-9999 rejected"
    assert "sk-live-INDIRECT-9999" not in auth.redact(leaked)


def test_redact_masks_a_helper_secret_without_running_the_helper(tmp_path, monkeypatch):
    """A `!command` secret is masked once it has been used, and redact() itself
    never shells out — it runs on error paths."""
    monkeypatch.setenv(auth.EXEC_ENV_VAR, "1")
    calls = tmp_path / "calls"
    auth.set_credential(
        "vault",
        {"base_url": "https://v.test/v1", "key": f"!echo hit >> {calls}; echo sk-cmd-SECRET-8888"},
    )
    auth.resolve()                       # the turn expands the key once
    before = calls.read_text().count("hit")
    assert "sk-cmd-SECRET-8888" not in auth.redact("401 from sk-cmd-SECRET-8888")
    assert calls.read_text().count("hit") == before   # redact spawned nothing


def test_display_endpoint_agrees_with_resolve(monkeypatch):
    """The header's endpoint must be the one the turn uses. Read straight from
    OPENAI_API_BASE instead and it names api.openai.com while the request goes to
    the credential's gateway — the endpoint it never reaches."""
    monkeypatch.setenv("OPENAI_API_BASE", "https://api.openai.com/v1")
    auth.set_credential("gw", {
        "type": "api_key", "key": "sk-gateway", "base_url": "https://gw.test/v1",
    })
    assert auth.display_endpoint() == "https://gw.test/v1"
    assert auth.display_endpoint() == auth.resolve()[1]
    assert "api.openai.com" not in auth.endpoint_label()

    # No credential: the environment, then the lane's default.
    auth.deactivate()
    assert auth.display_endpoint() == "https://api.openai.com/v1"
    monkeypatch.delenv("OPENAI_API_BASE")
    assert auth.display_endpoint() == auth.DEFAULT_ENDPOINT


def test_display_endpoint_never_expands_the_key(tmp_path, monkeypatch):
    """Same rule as display_model: the header repaints on every /login, /logout
    and model switch, and a `!command` helper would spawn a subprocess each time."""
    monkeypatch.setenv(auth.EXEC_ENV_VAR, "1")
    calls = tmp_path / "calls"
    auth.set_credential("vault", {
        "base_url": "https://v.test/v1",
        "key": f"!echo hit >> {calls}; echo sk-x",
    })
    for _ in range(10):
        assert auth.display_endpoint() == "https://v.test/v1"
    assert not calls.exists(), "display_endpoint ran the secret helper"


def test_display_model_never_expands_the_key(tmp_path, monkeypatch):
    """The status bar repaints on a 0.1s timer, so its lookup must not run a
    secret helper — that put ~10 subprocess spawns a second on the UI thread."""
    monkeypatch.setenv(auth.EXEC_ENV_VAR, "1")
    calls = tmp_path / "calls"
    auth.set_credential(
        "vault",
        {"model": "acme-1", "key": f"!echo hit >> {calls}; echo sk-x"},
    )
    for _ in range(10):
        assert auth.display_model() == "acme-1"
    assert not calls.exists(), "display_model ran the secret helper"
