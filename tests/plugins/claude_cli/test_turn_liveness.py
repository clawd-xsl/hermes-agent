"""Claude CLI turns follow the HTTP runtimes' timeout model: no wall-clock cap by
default, a provider-request timeout per request, and the turn liveness watchdog for a
turn that stops moving. These pin the pieces that make a wedged child still end."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from plugins.claude_cli import liveness
from plugins.claude_cli.runtime import _native_timeouts
from plugins.claude_cli.session import ClaudeCliSession

from tests.plugins.claude_cli.test_session import _session


class _TouchingAgent:
    tools = []

    def __init__(self):
        self.touches = []

    def _touch_activity(self, desc, **_kwargs):
        self.touches.append(desc)


@pytest.fixture
def no_provider_timeout(monkeypatch):
    monkeypatch.setattr("hermes_cli.timeouts.get_provider_request_timeout", lambda _p, _m: None)
    monkeypatch.delenv("HERMES_API_TIMEOUT", raising=False)


@pytest.mark.parametrize("raw", [None, "", 0, "0", -5, "not-a-number"])
def test_a_turn_has_no_wall_clock_cap_unless_one_is_configured(no_provider_timeout, raw):
    agent = SimpleNamespace(provider="anthropic", model="claude-opus-5-5")
    cfg = {} if raw is None else {"turn_timeout_seconds": raw}

    assert _native_timeouts(agent, cfg) == (None, None)


def test_an_opted_in_turn_cap_is_kept_with_a_floor(no_provider_timeout):
    agent = SimpleNamespace(provider="anthropic", model="claude-opus-5-5")

    assert _native_timeouts(agent, {"turn_timeout_seconds": 1200})[0] == 1200.0
    assert _native_timeouts(agent, {"turn_timeout_seconds": 5})[0] == 30.0


def test_request_timeout_defaults_like_the_http_runtimes(tmp_path, monkeypatch):
    monkeypatch.delenv("HERMES_API_TIMEOUT", raising=False)
    session = _session(tmp_path, monkeypatch)
    try:
        assert session.turn_timeout is None
        assert session.request_timeout_seconds == 1800.0
        monkeypatch.setenv("HERMES_API_TIMEOUT", "900")
        assert session.request_timeout_seconds == 900.0
        session.turn_timeout = 600.0
        assert session.request_timeout_seconds == 595.0
        session.provider_request_timeout = 77.5
        assert session.request_timeout_seconds == 77.5
    finally:
        session.close()


def test_without_a_cap_the_tool_socket_has_no_timeout(tmp_path, monkeypatch):
    import json

    from plugins.claude_cli.mcp_proxy import LoopbackClient

    session = _session(tmp_path, monkeypatch)
    try:
        _, mcp_path = ClaudeCliSession._write_runtime_files(session)
        proxy_env = json.loads(mcp_path.read_text(encoding="utf-8"))["mcpServers"]["hermes"]["env"]
    finally:
        session.close()
    for key, value in proxy_env.items():
        monkeypatch.setenv(key, value)

    assert LoopbackClient()._request_timeout is None


def test_a_quiet_child_is_vouched_for_only_within_one_request_timeout(tmp_path, monkeypatch):
    session = _session(tmp_path, monkeypatch)
    agent = _TouchingAgent()
    session.loopback._agent = agent
    session.provider_request_timeout = 100.0
    try:
        now = time.monotonic()
        session._last_progress_at = now - 50.0  # a request may still be in flight
        assert liveness.report_alive(session, now, now - 31.0) == now
        assert agent.touches == ["waiting for Claude CLI response"]

        session._last_progress_at = now - 150.0  # nothing can still be in flight
        liveness.report_alive(session, now + 31.0, now)
        assert agent.touches == ["waiting for Claude CLI response"]
    finally:
        session.close()


def test_a_hermes_tool_call_through_the_loopback_is_progress(monkeypatch):
    from plugins.claude_cli.loopback import ClaudeToolLoopback

    marks = []
    session = SimpleNamespace(_last_progress_at=0.0)
    loopback = ClaudeToolLoopback.__new__(ClaudeToolLoopback)
    loopback._agent = SimpleNamespace(_claude_cli_session=session)

    def call_tool(params, execution_id=""):
        marks.append(session._last_progress_at)
        return "ok"

    monkeypatch.setattr(loopback, "_call_tool", call_tool, raising=False)
    before = time.monotonic()

    assert loopback._call_tool_with_progress({"name": "x"}) == "ok"
    assert marks[0] >= before  # marked as the tool started
    assert session._last_progress_at >= marks[0]  # and again as it finished


def test_an_interrupt_a_wedged_child_never_answers_still_ends_the_turn(tmp_path, monkeypatch):
    """The liveness watchdog's abort reaches the session as interrupt(); a wedged child
    sends no terminal result, so without a turn cap only the grace stop ends the turn."""
    monkeypatch.setattr(liveness, "INTERRUPT_GRACE_SECONDS", 0.2)
    session = _session(tmp_path, monkeypatch)
    alive = {"value": True}
    monkeypatch.setattr(type(session), "is_alive", property(lambda _self: alive["value"]))
    monkeypatch.setattr(session, "ensure_started", lambda: None)
    monkeypatch.setattr(session, "_stop_process", lambda **_kwargs: alive.update(value=False))

    def write(payload):
        if payload.get("type") == "user":  # the child takes the prompt, then wedges
            threading.Timer(0.05, session.interrupt).start()

    monkeypatch.setattr(session, "_write_json", write)
    outcome = {}

    def run():
        outcome["result"] = session._run_turn_once(
            user_input="hang", messages=[{"role": "user", "content": "hang"}], task_id="wedged",
            stream_callback=None, projection_callback=None, bootstrap_messages=None,
            before_next_model_callback=None, iteration_post_callback=None, api_retry_callback=None,
        )

    worker = threading.Thread(target=run, daemon=True)
    try:
        worker.start()
        worker.join(10)
        assert not worker.is_alive(), "an unanswered interrupt must not leave the turn hanging"
        assert outcome["result"].interrupted is True
        assert outcome["result"].should_retire is True
        assert outcome["result"].error is None
    finally:
        alive["value"] = False
        session.close()
