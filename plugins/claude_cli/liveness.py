"""How a Claude CLI turn stays alive, and how a wedged one still ends.

A Claude CLI turn follows the HTTP runtimes' timeout model: no wall-clock cap by
default, a provider-request timeout per request (Claude Code's ``API_TIMEOUT_MS``), each
Hermes tool's own timeout, and the turn liveness watchdog (``agent.turn_liveness``) for a
turn that stops moving. ``model.claude_cli.turn_timeout_seconds`` opts into a hard cap.

Claude Code runs its tool loop privately, so the session reports the turn alive while
the child is quiet only as long as a provider request could still be in flight, as the
HTTP runtimes do during a slow provider wait. Past that the watchdog sees the stall and
interrupts; a child that never answers the interrupt is stopped after a grace period.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Optional

logger = logging.getLogger(__name__)

# The request timeout when none is configured: the same HERMES_API_TIMEOUT default
# every HTTP runtime uses.
DEFAULT_REQUEST_TIMEOUT_SECONDS = 1800.0
HEARTBEAT_SECONDS = 30.0
# How long an interrupted turn may take to answer the native interrupt before the
# child is stopped: a wedged child never sends its terminal result.
INTERRUPT_GRACE_SECONDS = 30.0


def turn_cap(value: Any) -> Optional[float]:
    """An optional whole-turn cap in seconds: None (no cap) unless positive."""
    try:
        seconds = float(value) if value is not None else 0.0
    except (TypeError, ValueError):
        return None
    return seconds if seconds > 0 else None


def request_timeout(session: Any) -> float:
    """Claude Code's provider-request timeout: the configured provider timeout, else
    five seconds inside an opted-in turn cap (so Claude reports a structured error
    before Hermes stops the turn), else the HTTP runtimes' default."""
    if session.provider_request_timeout is not None:
        return session.provider_request_timeout
    if session.turn_timeout is not None:
        return max(1.0, session.turn_timeout - 5.0)
    try:
        seconds = float(os.environ.get("HERMES_API_TIMEOUT") or DEFAULT_REQUEST_TIMEOUT_SECONDS)
    except ValueError:
        return DEFAULT_REQUEST_TIMEOUT_SECONDS
    return seconds if seconds > 0 else DEFAULT_REQUEST_TIMEOUT_SECONDS


def mark_progress(session: Any) -> None:
    """Record that the turn moved: a Hermes tool call through the loopback started or
    finished while Claude Code waited on it quietly."""
    session._last_progress_at = time.monotonic()


def report_alive(session: Any, now: float, last_heartbeat: float) -> float:
    """Stamp the agent's activity clock every heartbeat interval while the turn could
    still be legitimately busy: some sign of progress (a Claude event, or a Hermes tool
    call through the loopback) came within one provider-request timeout. A child quiet
    for longer has nothing in flight, so the session stops vouching for it and the turn
    liveness watchdog sees the stall. Called on every loop pass, quiet or not, since a
    busy stream may never leave the event queue empty for long. Returns the new
    heartbeat time."""
    if now - last_heartbeat < HEARTBEAT_SECONDS:
        return last_heartbeat
    if now - session._last_progress_at <= session.request_timeout_seconds:
        touch_activity = getattr(getattr(session.loopback, "_agent", None), "_touch_activity", None)
        if callable(touch_activity):
            touch_activity("waiting for Claude CLI response")
    return now


def stop_unanswered_interrupt(session: Any, now: float) -> None:
    """Stop a child that has not answered an interrupt within the grace period.

    interrupt() asks Claude Code to end the turn and waits for its terminal result; a
    wedged child never sends one. Without a turn cap (the turn loop's deadline is then
    infinite), this is what lets a liveness abort, or /stop, actually end such a turn."""
    requested_at = session._interrupt_requested_at
    if (
        requested_at is None
        or not session._interrupt_requested.is_set()
        or now - requested_at < INTERRUPT_GRACE_SECONDS
        or not session.is_alive
    ):
        return
    logger.warning(
        "Claude CLI did not answer an interrupt within %.0fs; stopping the child (owner=%s)",
        INTERRUPT_GRACE_SECONDS, session.owner_key,
    )
    session._stop_process()
