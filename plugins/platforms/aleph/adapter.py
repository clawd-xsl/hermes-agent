"""Aleph platform adapter: the iOS app as a Hermes messaging channel.

A direct conversation between one person and the agent, spoken over Aleph's own WebSocket protocol
(Aleph repo, ``docs/protocol.md``): the main chat (``main``, the home channel) and side chats the person
opens beside it, each a DM with a ``chat_id`` of its own, so a Hermes session of its own. Everything
that changes a thread is logged, all chats in one log with one ``seq``, so a phone that was offline
catches up; drafts and typing are live only. Every event about a chat names it (``chat``).

Map onto the base adapter:

- inbound ``message.send`` -> ``handle_message`` (idempotent by the phone's message id), echoed as
  ``message.new``;
- ``send`` / ``edit_message`` / ``delete_message`` -> ``message.new`` / ``.edit`` / ``.delete``;
- inbound ``message.delete`` -> the person deletes a message or one attachment of it, files and all
  (``AlephStore.delete_message``, the path the agent's ``delete_message`` takes too);
- ``send_draft`` -> live ``draft`` (whole text); the next text ``send`` carries its ``draft_id``;
- ``send_typing`` / ``stop_typing`` / status text -> live ``typing``;
- ``_send_exec_approval_prompt`` / ``send_clarify`` -> ``approval.request`` / ``clarify.request``;
- ``send_image_file`` / ``send_document`` / ``send_voice`` / ``send_video`` -> attachments;
- ``on_processing_start`` -> ``receipt`` (the turn that takes the person's messages has started);
- ``chat.create`` / ``chat.delete`` -> a side chat opened, or ended (``/new``) and dropped;
- ``on_session_title`` -> ``chat.update`` (a side chat's session titles);
- projects (coding agents in folders, their threads, the folder browser) -> ``projects.service.Projects``,
  in the same log.

Everything to and from the phone is end-to-end encrypted with Noise (``noise.py``): a device pairs
once by scanning a QR code (``hermes aleph pair``, then the ``/aleph/v1/pair`` handshake) and is known
by its static key from then on. Files are encrypted with keys of their own (``files.py``). Logged events
that notify are pushed through APNs, content-free, to every device with a push token that is not
active (protocol "Push"); pushing never holds up logging or delivery.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import logging
import math
import mimetypes
import os
import re
import secrets
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from gateway.config import Platform, PlatformConfig
from gateway.platforms._shared import extra_or_secret
from gateway.platforms.base import (
    BasePlatformAdapter, ExecApprovalPrompt, MessageEvent, MessageType, SendResult, cache_media_bytes_async)
from gateway.platforms.helpers import MessageDeduplicator

from plugins.platforms.aleph import noise
from plugins.platforms.aleph import activity, bubbles, reactions, replies
from plugins.platforms.aleph.profile import AVATAR_SIDE, DEFAULT_NAME, Avatar, Clip, ProfileError
from plugins.platforms.aleph.files import TicketBook, decrypt_file, encrypt_file, file_url
from plugins.platforms.aleph.noise import b64url, from_b64url
from plugins.platforms.aleph.projects.backend import Backend
from plugins.platforms.aleph.projects.claude import ClaudeBackend
from plugins.platforms.aleph.projects.codex import CodexBackend
from plugins.platforms.aleph.projects.requests import DEFAULT_TIMEOUT
from plugins.platforms.aleph.projects.service import DEFAULT_PROJECTS_ROOT, Projects
from plugins.platforms.aleph.push import (
    BODY_MESSAGE, ENVIRONMENTS, ApnsConfig, ApnsSender, build_background_payload, build_payload, card_id,
    push_body_for)
from plugins.platforms.aleph.schedule import Schedule, ScheduleError
from plugins.platforms.aleph.server import (
    BUSY, INVALID_PARAMS, METHOD_NOT_FOUND, AlephServer, Connection, RpcError, event_frame)
from plugins.platforms.aleph.store import AlephStore, Chat, Device, LoggedEvent, load_or_create_server_key

logger = logging.getLogger(__name__)

PLATFORM_NAME = "aleph"
HISTORY_PAGE_DEFAULT = 200
HISTORY_PAGE_MAX = 500
# Pages being read at once across connections; a load past this is told to try again (4002).
MAX_HISTORY_LOADS = 4
SCHEDULE_CALLS = frozenset({"schedule.list", "schedule.pause", "schedule.resume", "schedule.run",
                            "schedule.delete"})
CHAT_ID = "main"  # the main chat: the home channel, always there
CHAT_NAME = "Aleph"
MAX_CHAT_ID = 128
QUIET_PUSH_SECONDS = 10.0
FILE_ID = re.compile(r"f_[0-9a-f]{32}")  # the server's own form, f_<uuid4 hex>, which the phone also picks
MAX_CHAT_TITLE = 100  # code points, as Hermes's session titles (SessionDB.MAX_TITLE_LENGTH)
# A side chat nobody has written in for this long is deleted (``side_chat_idle_days``; 0 keeps them).
DEFAULT_SIDE_CHAT_IDLE_DAYS = 30
IDLE_SWEEP_SECONDS = 3600
# Every paired device is the owner's: every inbound message is from this one sender.
OWNER_ID = "owner"
# The agent's name until it picks its own with the ``aleph_set_profile`` tool (protocol "Agent profile").
AGENT_NAME = DEFAULT_NAME
OWNER_NAME = "Owner"
DEFAULT_PORT = 8650
DEFAULT_HOST = "127.0.0.1"
DEFAULT_HISTORY_LIMIT = 200000
# Generous: Aleph renders long Markdown itself, and drafts stream the whole reply anyway.
MAX_MESSAGE_LENGTH = 32000
MAX_TEXT_CHARS = 64000
MAX_ATTACHMENTS = 20
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
MAX_PLACE_TEXT = 200
# A text file this small is put into the message itself, as other channels do; larger ones and
# binary files reach the agent as a path it reads.
MAX_INLINE_TEXT_BYTES = 100 * 1024
# What the phone may tell about an upload (layout before download), within sane bounds.
MAX_MEDIA_SIDE = 100_000
MAX_MEDIA_SECONDS = 7 * 24 * 3600
# How often the gateway reloads paired keys and the pending pairing written by the CLI (another
# process): a revoked device is cut off, and a new pairing becomes reachable, within this.
DEVICE_POLL_SECONDS = 1.0
LAST_SEEN_INTERVAL = 60.0
_PUSH_TOKEN = re.compile(r"^[0-9a-fA-F]{16,400}$")

# ExecApprovalPrompt styles -> protocol styles.
_APPROVAL_STYLES = {"primary": "primary", "danger": "destructive"}


def now_iso() -> str:
    """ISO 8601 with the local offset and milliseconds (protocol "Frames")."""
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def check_aleph_requirements() -> bool:
    try:
        import aiohttp
    except ImportError:
        return False
    return True


def setting(config_extra: Optional[dict], key: str, env: str, default: Any = "") -> str:
    return str(extra_or_secret(config_extra or {}, key, env, default) or "").strip()


def resolve_state_dir(extra: Optional[dict]) -> Path:
    state_dir = setting(extra, "state_dir", "ALEPH_STATE_DIR")
    if state_dir:
        return Path(state_dir).expanduser()
    from hermes_constants import get_hermes_home
    return get_hermes_home() / "aleph"


def apns_config(extra: Optional[dict]) -> Optional[ApnsConfig]:
    return ApnsConfig.from_settings(
        key_file=setting(extra, "apns_key_file", "ALEPH_APNS_KEY_FILE"),
        key_id=setting(extra, "apns_key_id", "ALEPH_APNS_KEY_ID"),
        team_id=setting(extra, "apns_team_id", "ALEPH_APNS_TEAM_ID"),
        topic=setting(extra, "apns_topic", "ALEPH_APNS_TOPIC"))


def _file_kind(cached_kind: str, mime: str, name: str) -> str:
    """Protocol attachment kind: image, video, audio, voice or file."""
    if cached_kind == "image":
        return "image"
    if cached_kind == "video":
        return "video"
    if cached_kind == "audio":
        return "voice" if (mime in ("audio/ogg", "audio/opus") or "voice" in name.lower()) else "audio"
    return "file"


def upload_limit() -> int:
    """The largest file the phone may upload: 200 MB, or less when the gateway's own inbound media cap
    (``gateway.max_inbound_media_bytes``, 128 MB by default) is lower, since the file must fit it to
    reach the agent."""
    from gateway.platforms.base import get_inbound_media_max_bytes
    try:
        gateway_cap = int(get_inbound_media_max_bytes())
    except Exception:
        gateway_cap = 0
    return min(MAX_UPLOAD_BYTES, gateway_cap) if gateway_cap > 0 else MAX_UPLOAD_BYTES


def _place_text(value: Any, field: str) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str):
        raise RpcError(INVALID_PARAMS, f"location.{field} must be a string")
    text = " ".join(value.split())  # one line
    if len(text) > MAX_PLACE_TEXT:
        raise RpcError(INVALID_PARAMS, f"location.{field} is longer than {MAX_PLACE_TEXT} characters")
    return text or None


def clean_location(raw: Any) -> Optional[dict[str, Any]]:
    """``message.send``'s ``location``: ``{latitude, longitude, name?, address?}``, validated."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise RpcError(INVALID_PARAMS, "location must be an object")
    point: dict[str, Any] = {}
    for field, bound in (("latitude", 90.0), ("longitude", 180.0)):
        value = raw.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
                or not -bound <= value <= bound:
            raise RpcError(INVALID_PARAMS, f"location.{field} must be a number from {-bound:g} to {bound:g}")
        point[field] = float(value)
    for field in ("name", "address"):
        text = _place_text(raw.get(field), field)
        if text:
            point[field] = text
    return point


def location_note(point: dict[str, Any], text: str = "") -> str:
    """The note a shared pin reaches the agent as, the way other channels word it, then the message's
    own text."""
    from urllib.parse import quote
    lat, lon = point["latitude"], point["longitude"]
    lines = ["[The user shared a location pin.]"]
    if point.get("name"):
        lines.append(f"Place: {point['name']}")
    if point.get("address"):
        lines.append(f"Address: {point['address']}")
    link = f"https://maps.apple.com/?ll={lat},{lon}" + (f"&q={quote(point['name'])}" if point.get("name") else "")
    lines += [f"latitude: {lat}", f"longitude: {lon}", f"Map: {link}"]
    note = "\n".join(lines)
    return f"{note}\n\n{text}" if text.strip() else note


def _upload_hints(upload: dict[str, Any]) -> dict[str, Any]:
    """``width``/``height``/``duration`` the phone gave for an upload, keeping only sane values."""
    hints: dict[str, Any] = {}
    for field in ("width", "height"):
        value = upload.get(field)
        if isinstance(value, int) and not isinstance(value, bool) and 0 < value <= MAX_MEDIA_SIDE:
            hints[field] = value
    duration = upload.get("duration")
    if isinstance(duration, (int, float)) and not isinstance(duration, bool) and math.isfinite(duration) \
            and 0 <= duration <= MAX_MEDIA_SECONDS:
        hints["duration"] = round(float(duration), 3)
    return hints


def _inline_text(path: str, name: str, mime: str, kind: str) -> Optional[str]:
    """A small text file's content, to put into the message; None for anything else."""
    from gateway.platforms.base import _TEXT_INJECT_EXTENSIONS
    if kind != "file":
        return None
    ext = os.path.splitext(name or path)[1].lower()
    if ext not in _TEXT_INJECT_EXTENSIONS and not mime.startswith("text/"):
        return None
    try:
        if os.path.getsize(path) > MAX_INLINE_TEXT_BYTES:
            return None
        with open(path, "rb") as handle:
            return handle.read().decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def _media_message_type(kind: str) -> MessageType:
    return {"image": MessageType.PHOTO, "video": MessageType.VIDEO, "audio": MessageType.AUDIO,
            "voice": MessageType.VOICE}.get(kind, MessageType.DOCUMENT)


def _image_size(path: str) -> Optional[tuple[int, int]]:
    try:
        from PIL import Image
        with Image.open(path) as image:
            return int(image.width), int(image.height)
    except Exception:
        return None


@dataclass(frozen=True)
class ReplaySnapshot:
    latest: int
    reset: bool
    events: list[LoggedEvent]
    # On a reset: every side chat that exists, as its ``chat.new`` payload, and every project with
    # its threads.
    chats: Optional[list[dict[str, Any]]] = None
    projects: Optional[list[dict[str, Any]]] = None




@dataclasses.dataclass
class _BubbleRun:
    """A reply streaming in bubbles: its parts logged so far. Part n streams as draft ``base`` (n = 0)
    or ``base.n``."""
    base: str
    parts: list[tuple[str, str]] = dataclasses.field(default_factory=list)  # (message id, text)
    streamed: list[str] = dataclasses.field(default_factory=list)  # its parts as of the latest frame
    cuts: list[tuple[int, str]] = dataclasses.field(default_factory=list)  # see ``bubbles.cut``

    @property
    def wire_id(self) -> str:
        return self.base if not self.parts else f"{self.base}.{len(self.parts)}"


def _bare_question(question: str) -> str:
    """The question without the typed-"skip" hint the gateway appends for text platforms."""
    from agent.i18n import t
    hint = t("gateway.clarify.skip_hint")
    text = str(question or "")
    return text[: -len(hint)].rstrip() if hint and text.endswith(hint) else text.strip()


def _clarify_answer(card: dict[str, Any], response: str) -> dict[str, Any]:
    """``{answer, choices}`` for what the agent got: the labels it names and their indices (a typed
    "2" resolves to its label), or the typed text with no choices."""
    from tools.clarify_tool import strip_recommended
    labels = card["labels"]
    names: Any = [response]
    if card["multi"]:
        try:
            names = json.loads(response)
        except ValueError:
            names = [response]
        if not isinstance(names, list):
            names = [response]
    picks = [labels.index(strip_recommended(str(name))) if strip_recommended(str(name)) in labels else None
             for name in names]
    if picks and None not in picks:
        return {"answer": ", ".join(labels[i] for i in picks), "choices": picks}
    return {"answer": response, "choices": None}


def _check_picks(picks: Any, labels: list[str], multi: bool) -> None:
    """``clarify.respond``'s ``choices``: distinct indices of the listed labels, one unless ``multi``."""
    if (not isinstance(picks, list) or not picks or len(set(map(repr, picks))) != len(picks)
            or any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < len(labels) for i in picks)):
        raise RpcError(INVALID_PARAMS, "choices must be distinct indices of the listed choices, or skip: true")
    if len(picks) > 1 and not multi:
        raise RpcError(INVALID_PARAMS, "this question takes one choice")


def _chat_title(text: str) -> str:
    """A chat title: one line, whitespace runs collapsed, at most ``MAX_CHAT_TITLE`` code points; ""
    when nothing is left."""
    return " ".join(text.split())[:MAX_CHAT_TITLE].rstrip()

class AlephAdapter(BasePlatformAdapter):
    """The Aleph channel; see the module docstring for the mapping."""

    supports_code_blocks = True
    supports_status_text = True
    # Asks the gateway to tag tool-progress sends (``metadata["_tool_progress"]``) so they are
    # logged as ``kind: tool`` rows instead of agent text.
    MARKS_TOOL_PROGRESS = True
    MAX_MESSAGE_LENGTH = MAX_MESSAGE_LENGTH

    def __init__(self, config: PlatformConfig) -> None:
        extra = config.extra if isinstance(config.extra, dict) else {}
        config.extra = extra
        # A paired device's token authenticates the one owner; the gateway's allowlist admits them.
        extra.setdefault("allow_from", [OWNER_ID])
        super().__init__(config, Platform(PLATFORM_NAME))
        self.chat_id = CHAT_ID
        self.host = str(extra_or_secret(extra, "host", "ALEPH_HOST", DEFAULT_HOST) or DEFAULT_HOST).strip()
        self.port = self._int_setting(extra, "port", "ALEPH_PORT", DEFAULT_PORT)
        self.history_limit = self._int_setting(extra, "history_limit", "ALEPH_HISTORY_LIMIT", DEFAULT_HISTORY_LIMIT)
        self.side_chat_idle_days = self._int_setting(extra, "side_chat_idle_days", "ALEPH_SIDE_CHAT_IDLE_DAYS",
                                                     DEFAULT_SIDE_CHAT_IDLE_DAYS)
        self.state_dir = resolve_state_dir(extra)
        self.projects_root = Path(setting(extra, "projects_root", "ALEPH_PROJECTS_ROOT")
                                  or DEFAULT_PROJECTS_ROOT).expanduser()
        # The coding agents' HOME: their sign-ins, config and transcripts live there.
        from hermes_constants import get_hermes_home
        projects_home = setting(extra, "projects_home", "ALEPH_PROJECTS_HOME")
        projects_home = Path(projects_home).expanduser() if projects_home else get_hermes_home()
        # Seconds a project's request waits for the person before it is declined.
        self.request_timeout = self._int_setting(extra, "request_timeout", "ALEPH_REQUEST_TIMEOUT", DEFAULT_TIMEOUT)
        self.apns_config = apns_config(extra)
        self._push: Optional[ApnsSender] = None
        self._push_tasks: set[asyncio.Task] = set()
        self._push_problems_reported: set[tuple[str, str]] = set()
        # Cards pushed and not settled yet, by card_id: their settling takes them off the Lock Screen.
        self._pushed_cards: set[tuple[str, str]] = set()
        self._device_watch: Optional[asyncio.Task] = None
        self._idle_sweep: Optional[asyncio.Task] = None
        self._schedule: Optional[Schedule] = None
        self._projects: Optional[Projects] = None
        # The coding agents projects run on, by id; kept across reconnects.
        self.project_backends: dict[str, Backend] = {
            "claude": ClaudeBackend(projects_home), "codex": CodexBackend(projects_home)}
        self._history_loads = 0
        # The side chats that exist (``main`` always does), and those deleted while running: what the
        # gateway still sends them (the /new that ended the session, a late reply) goes nowhere.
        self._chats: dict[str, Chat] = {}
        self._deleted_chats: set[str] = set()
        self._chat_lock = asyncio.Lock()
        self._last_seen: dict[str, float] = {}
        self.static: Optional[noise.KeyPair] = None
        # What the handshakes may consult before anyone is authenticated: memory only.
        self._device_keys: dict[bytes, Device] = {}
        self._pending: Optional[tuple[bytes, float]] = None
        # Counts in-process changes to the devices and the pairing, so a device check whose read
        # started before one never puts back what it replaced.
        self._local_changes = 0
        self._tickets: Optional[TicketBook] = None
        # The agent's profile (name, avatar and its clips), loaded at connect; only the aleph tools
        # change it.
        self._profile_name = AGENT_NAME
        self._avatar: Optional[dict[str, Any]] = None  # the avatar's file description, without a url
        self._avatar_digest = ""
        self._avatar_updated_at = ""
        # Clip name -> {"file": its file description, without a url, "digest": the MP4's sha256}.
        self._clips: dict[str, dict[str, Any]] = {}
        self._profile_lock = asyncio.Lock()
        # Activity (protocol "Activity"): the message each chat's turn answers, its open steps (in
        # start order), and the status line they give.
        self._turn_message: dict[str, Optional[str]] = {}
        self._open_steps: dict[str, list[tuple[str, dict[str, Any]]]] = {}  # chat -> [(raw tool, step)]
        self._activity_status: dict[str, Optional[str]] = {}
        # The person's reactions since their last message in each chat: chat -> {message id -> emoji},
        # oldest first. They reach the agent in front of the next message there (protocol "Reactions").
        self._pending_reactions: dict[str, dict[str, str]] = {}
        self._dedup = MessageDeduplicator(max_size=5000, ttl_seconds=3600)
        self._store: Optional[AlephStore] = None
        self._server: Optional[AlephServer] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self.append_lock = asyncio.Lock()
        self._intake_lock = asyncio.Lock()
        # Live state replayed to a phone that connects mid-turn.
        self._draft_wire_ids: dict[int, str] = {}  # stream consumer draft id -> wire draft id
        self._open_draft: dict[str, tuple[str, str]] = {}  # chat -> (wire draft id, latest text)
        # Wire ids of drafts a message took over or the turn dropped: a late frame never reopens one.
        self._ended_drafts: dict[str, None] = {}
        self._bubbles: dict[str, _BubbleRun] = {}  # chat -> the streamed reply's parts already logged
        self._options: dict[str, list[str]] = {}  # chat -> aleph_options for the turn's next reply
        self._last_push_at: dict[str, float] = {}  # chat -> its last pushed message (monotonic)
        self._typing: dict[str, Optional[str]] = {}  # chat -> status while the agent works
        self._draft_prefix = secrets.token_hex(3)
        # Cards awaiting an answer.
        self._approvals: dict[str, dict[str, Any]] = {}
        self._clarifies: dict[str, dict[str, Any]] = {}
        # Receipt watermarks, per chat: the newest of the person's messages handed to the gateway, and
        # the newest a receipt covered.
        self._last_user_message: dict[str, str] = {}
        self._last_receipt: dict[str, str] = {}

    @staticmethod
    def _int_setting(extra: dict, key: str, env: str, default: int) -> int:
        raw = extra_or_secret(extra, key, env, default)
        try:
            return int(raw)
        except (TypeError, ValueError):
            logger.warning("Aleph: %s=%r is not a number; using %d", env, raw, default)
            return default

    # ── lifecycle ──────────────────────────────────────────────────────────────────────────────

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        self._loop = asyncio.get_running_loop()
        try:
            self._store = await asyncio.to_thread(AlephStore, self.state_dir, history_limit=self.history_limit)
        except Exception as exc:
            logger.error("Aleph: cannot open the event log in %s: %s", self.state_dir, exc)
            self._set_fatal_error("storage", f"cannot open {self.state_dir}: {exc}", retryable=False)
            return False
        try:
            self.static = noise.KeyPair.from_private(
                await asyncio.to_thread(load_or_create_server_key, self.state_dir))
        except (OSError, ValueError) as exc:
            logger.error("Aleph: cannot read the server key in %s: %s", self.state_dir, exc)
            self._set_fatal_error("storage", f"cannot read the server key: {exc}", retryable=False)
            await asyncio.to_thread(self._store.close)
            self._store = None
            return False
        self._tickets = TicketBook(self._store.files_dir / "uploads")
        await self._reload_devices()
        self._chats = {chat.id: chat for chat in await asyncio.to_thread(self._store.chats)}
        self._last_user_message, self._last_receipt = {}, {}
        for chat in (CHAT_ID, *self._chats):
            for marks, key in ((self._last_user_message, "last_user_message"), (self._last_receipt, "last_receipt")):
                value = await asyncio.to_thread(self._store.meta, f"{key}:{chat}")
                if value:
                    marks[chat] = value
        await self._load_profile()
        try:
            pending = json.loads(await asyncio.to_thread(self._store.meta, "pending_reactions") or "{}")
            self._pending_reactions = pending if isinstance(pending, dict) else {}
        except ValueError:
            self._pending_reactions = {}
        await self._settle_stale_cards()
        self._projects = Projects(self, root=self.projects_root, backends=self.project_backends)
        await self._projects.start()
        self._server = AlephServer(self, host=self.host, port=self.port, static=self.static)
        try:
            await self._server.start()
        except OSError as exc:
            logger.error("Aleph: cannot listen on %s:%d: %s", self.host, self.port, exc)
            self._set_fatal_error("listen", f"cannot listen on {self.host}:{self.port}: {exc}", retryable=True)
            await asyncio.to_thread(self._store.close)
            self._store = self._server = None
            return False
        port = self._server.bound_port or self.port
        logger.info("Aleph: listening on ws://%s:%d/aleph/v1/ws", self.host, port)
        self._push = ApnsSender.create(self.apns_config)
        devices = await asyncio.to_thread(self._store.devices)
        logger.info("Aleph: %d paired device(s); push %s", len(devices),
                    f"on ({self.apns_config.topic})" if self._push else "off")
        self._device_watch = asyncio.create_task(self._watch_devices())
        self._schedule = Schedule(lambda: self._live("schedule.changed", {}))
        self._schedule.start()
        if self.side_chat_idle_days > 0:
            self._idle_sweep = asyncio.create_task(self._sweep_idle_chats())
        self._mark_connected(listener_base=f"http://{self.host}:{port}")
        return True

    async def disconnect(self) -> None:
        server, store, push, watch = self._server, self._store, self._push, self._device_watch
        sweep, self._idle_sweep = self._idle_sweep, None
        schedule, self._schedule = self._schedule, None
        projects = self._projects
        if schedule is not None:
            await schedule.stop()
        if projects is not None:
            await projects.stop()
        self._server = self._store = self._push = self._device_watch = self._projects = None
        for task in (watch, sweep):
            if task is not None:
                task.cancel()
        for task in list(self._push_tasks):
            task.cancel()
        if push is not None:
            await push.close()
        if server is not None:
            await server.stop()
        if store is not None:
            await asyncio.to_thread(store.close)
        self._mark_disconnected()

    @property
    def store(self) -> AlephStore:
        if self._store is None:
            raise RuntimeError("Aleph adapter is not connected")
        return self._store

    @property
    def projects(self) -> Projects:
        if self._projects is None:
            raise RuntimeError("Aleph adapter is not connected")
        return self._projects

    # ── fan-out ────────────────────────────────────────────────────────────────────────────────

    async def _log(self, event_type: str, payload: dict[str, Any], *,
                   message: Optional[dict[str, Any]] = None, push_body: Optional[str] = None) -> LoggedEvent:
        """Append one logged event and broadcast it, in seq order; push it if it notifies (or, with
        ``push_body``, regardless of its kind)."""
        async with self.append_lock:
            event = await asyncio.to_thread(self.store.append, event_type, payload, message=message)
            self._broadcast(event)
        self._schedule_push(event, push_body)
        return event

    def _broadcast(self, event: LoggedEvent) -> None:
        """Under ``append_lock``: a logged event to every connected phone."""
        if self._server is not None:
            self._server.broadcast(event_frame(event.type, event.payload, event.seq))

    # ── devices ────────────────────────────────────────────────────────────────────────────────

    def known_device(self, public_key: Optional[bytes]) -> Optional[Device]:
        """The paired device a handshake's static key belongs to, or ``None`` (unknown or revoked).
        From memory: called before the peer is authenticated."""
        return self._device_keys.get(bytes(public_key)) if public_key else None

    async def device_seen(self, device: Device) -> None:
        """After a handshake: record when the device was last seen (at most once a minute)."""
        now = time.time()
        if self._store is not None and now - self._last_seen.get(device.id, 0.0) >= LAST_SEEN_INTERVAL:
            self._last_seen[device.id] = now
            await asyncio.to_thread(self.store.touch_device, device.id, now)

    def pending_pairing(self) -> Optional[tuple[bytes, float]]:
        """(secret, expires_at) of the pending pairing, from memory."""
        pending = self._pending
        return pending if pending is not None and pending[1] > time.time() else None

    async def _reload_devices(self) -> bool:
        """Read the devices and the pairing from the database; False when an in-process change
        landed during the read, which then stands until the next check."""
        store = self._store
        if store is None:
            return False
        changes = self._local_changes
        devices = await asyncio.to_thread(store.devices)
        pending = await asyncio.to_thread(store.pending_pairing)
        if changes != self._local_changes:
            return False
        self._device_keys = {device.public_key: device for device in devices}
        self._pending = pending
        return True

    async def complete_pairing(self, secret: bytes, public_key: bytes, *, name: str,
                               model: str) -> Optional[dict[str, Any]]:
        """The pairing handshake's first message decrypted with ``secret``: record the device, spend
        the secret, and tell every device in the thread. ``None`` if the secret was replaced meanwhile."""
        if self._store is None:
            return None
        device = await asyncio.to_thread(self.store.complete_pairing, secret, public_key, name=name, model=model)
        if device is None:
            return None
        self._pending = None
        self._device_keys[device.public_key] = device
        self._local_changes += 1
        logger.info("Aleph: paired %s (%s, %s)", device.name, device.model or "unknown model", device.id)
        message_id = str(uuid.uuid4())
        text = f"New device paired: {device.name}"
        await self._log("message.new", {"chat": CHAT_ID, "id": message_id, "sender": "agent", "text": text,
                                        "attachments": [], "created_at": now_iso(), "kind": "system"},
                        message={"id": message_id, "sender": "agent", "kind": "system", "text": text,
                                 "attachments": []},
                        push_body=BODY_MESSAGE)
        return {"device_id": device.id, "agent": {"name": self._profile_name}}

    async def _watch_devices(self) -> None:
        """Pick up what the CLI (another process) changed: revoked devices lose their connections,
        and a new pairing becomes reachable."""
        while True:
            await asyncio.sleep(DEVICE_POLL_SECONDS)
            try:
                server = self._server
                if server is None or self._store is None:
                    return
                if await self._reload_devices() and server.connections:
                    await server.close_devices({device.id for device in self._device_keys.values()})
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.debug("Aleph: device check failed", exc_info=True)

    async def _register_push(self, conn: Connection, params: dict[str, Any]) -> None:
        token, environment = params.get("token"), params.get("environment")
        if token is not None:
            if not isinstance(token, str) or not _PUSH_TOKEN.match(token):
                raise RpcError(INVALID_PARAMS, "token must be an APNs device token in hex, or null")
            if environment not in ENVIRONMENTS:
                raise RpcError(INVALID_PARAMS, "environment must be development or production")
            token = token.lower()
        await asyncio.to_thread(self.store.set_push_token, conn.device_id, token,
                                environment if token is not None else None)
        logger.info("Aleph: %s %s push (%s)", conn.device_id, "registered for" if token else "unregistered from",
                    environment if token else "none")

    def _report_push_config_problem(self, result) -> None:
        """A setup problem fails every push the same way: say so once (per topic and reason) at
        ERROR, with what to fix, and keep the rest quiet."""
        topic = self.apns_config.topic if self.apns_config else "?"
        key = (topic, result.reason)
        if key in self._push_problems_reported:
            logger.debug("Aleph: push failed again: %d %s", result.status, result.reason)
            return
        self._push_problems_reported.add(key)
        logger.error("Aleph: push is not working for %s: APNs %d %s: %s. Pushes keep failing the same "
                     "way until it is fixed (reported once).", topic, result.status, result.reason,
                     result.config_problem)

    # ── push ───────────────────────────────────────────────────────────────────────────────────

    def _schedule_push(self, event: LoggedEvent, body: Optional[str] = None) -> None:
        """Fire and forget: a slow or failing APNs never delays the log or the WebSocket."""
        if self._push is None:
            return
        card = card_id(event.type, event.payload)
        if event.type.endswith(".resolved"):
            # A pushed card that settles leaves the Lock Screen: a background push wakes the app to
            # catch up and remove it.
            if card in self._pushed_cards:
                self._pushed_cards.discard(card)
                self._spawn_push(event, build_background_payload(event.seq), background=True)
            return
        body = body or push_body_for(event.type, event.payload)
        if body is None:
            return
        if card is not None:
            self._pushed_cards.add(card)
        # A reply in a few bubbles sounds once: a message pushed soon after the chat's last pushed one
        # comes silently. An approval or a question always sounds.
        sound = True
        if event.type == "message.new":
            chat, now = str(event.payload.get("chat") or CHAT_ID), time.monotonic()
            sound = now - self._last_push_at.get(chat, -math.inf) >= QUIET_PUSH_SECONDS
            self._last_push_at[chat] = now
        payload = event.payload
        if payload.get("project") is not None:
            scope = {"project": payload["project"], "thread": payload.get("thread") or payload["project"]}
        else:
            scope = {"chat": str(payload.get("chat") or CHAT_ID)}
        self._spawn_push(event, build_payload(body=body, seq=event.seq, sound=sound,
                                              time_sensitive=event.type == "approval.request", **scope))

    def _spawn_push(self, event: LoggedEvent, payload: dict[str, Any], *, background: bool = False) -> None:
        task = asyncio.create_task(self._push_event(event, payload, background=background))
        self._push_tasks.add(task)
        task.add_done_callback(self._push_tasks.discard)

    async def _push_event(self, event: LoggedEvent, payload: dict[str, Any], *, background: bool = False) -> None:
        sender, store, server = self._push, self._store, self._server
        if sender is None or store is None:
            return
        try:
            devices = await asyncio.to_thread(store.devices)
            active = server.active_device_ids() if server is not None else set()
            targets = [d for d in devices if d.push_token and d.id not in active]
            if not targets:
                return
            results = await asyncio.gather(
                *(sender.send(d.push_token, d.push_environment or "production", payload, background=background)
                  for d in targets),
                return_exceptions=True)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("Aleph: push for seq %d failed", event.seq, exc_info=True)
            return
        for device, result in zip(targets, results):
            if isinstance(result, BaseException):
                logger.warning("Aleph: push to %s failed: %s", device.id, result)
            elif result.token_is_dead:
                logger.info("Aleph: APNs rejected %s's push token (%d %s); dropping it",
                            device.id, result.status, result.reason)
                await asyncio.to_thread(store.drop_push_token, device.push_token)
            elif result.config_problem:
                self._report_push_config_problem(result)
            elif not result.ok:
                logger.warning("Aleph: push to %s failed: %d %s", device.id, result.status, result.reason)
            else:
                self._push_problems_reported.clear()  # fixed: a new breakage gets reported again
                logger.info("Aleph: pushed seq %d to %s (%s): APNs %d", event.seq, device.id,
                            device.push_environment or "production", result.status)

    def _live(self, event_type: str, payload: dict[str, Any]) -> None:
        """Broadcast a live-only event; safe from any thread (status text arrives off-loop)."""
        def emit() -> None:
            if self._server is not None:
                self._server.broadcast(event_frame(event_type, payload))
        self._on_loop(emit)

    def connection_closed(self, conn: Connection) -> None:
        """A phone's connection is gone: what it followed live ends."""
        if self._projects is not None:
            self._projects.connection_closed(conn)

    def live_state(self) -> tuple[list[dict[str, Any]], list[str]]:
        """The present, for a phone catching up, and the frames that show it. One entry for each chat
        where the agent is working now (typing, an open draft or a step still running), saying all of
        its state: the wire id of its open draft or None, and its typing ({"status"}) or None. A phone
        that missed a frame while away (a typing stop, a draft.clear) sets that state from here."""
        frames, working = [], {}

        def entry(chat: str) -> dict[str, Any]:
            return working.setdefault(chat, {"chat": chat, "draft": None, "typing": None})

        for chat, status in self._typing.items():
            if self._exists(chat):
                frames.append(event_frame("typing", self._typing_payload(chat, True, status)))
                entry(chat)["typing"] = {"status": status or None}
        for chat, (wire_id, text) in self._open_draft.items():
            if self._exists(chat):
                frames.append(event_frame("draft", {"chat": chat, "draft_id": wire_id, "text": text}))
                entry(chat)["draft"] = wire_id
        for chat, open_steps in self._open_steps.items():
            if self._exists(chat) and open_steps:
                frames += [event_frame("activity", dict(step)) for _raw, step in open_steps]
                entry(chat)
        if self._projects is not None:
            frames += self._projects.live_frames()
        return list(working.values()), frames

    async def replay_snapshot(self, after: int) -> ReplaySnapshot:
        """Under ``append_lock``: the events a phone that stored ``after`` is missing, or a reset.

        A reset replays nothing: the phone starts from the present (``latest``, the side chats, the
        projects) and pages older messages in with ``history.load``. It is the answer to a phone with
        nothing yet (``after`` 0), to one ahead of this log (a wiped or replaced server), and to one whose
        missing events were pruned for age."""
        latest = await asyncio.to_thread(self.store.latest)
        pruned = await asyncio.to_thread(self.store.pruned_through)
        if latest > 0 and (after == 0 or after > latest or after < pruned):
            chats = [{"chat": chat.id, "title": chat.title, "created_at": chat.created_at}
                     for chat in await asyncio.to_thread(self.store.chats)]
            return ReplaySnapshot(latest, True, [], chats, await self.projects.snapshot())
        events = await asyncio.to_thread(self.store.events_after, after, until=latest) if latest > after else []
        return ReplaySnapshot(latest, False, events)

    async def load_history(self, params: dict[str, Any], conn: Optional[Connection]) -> dict[str, Any]:
        """``history.load {chat, before, limit}`` or ``{thread, …}`` for a project thread: write one
        ``history.page`` into the connection's stream. Read and queued under ``append_lock``, so the
        page reflects every logged event queued on the connection before it and none after."""
        thread = params.get("thread")
        chat = self._chat_param(params) if thread is None else None
        before, limit = params.get("before"), params.get("limit", HISTORY_PAGE_DEFAULT)
        if isinstance(before, bool) or not isinstance(before, int) or before < 1:
            raise RpcError(INVALID_PARAMS, "before must be a seq (a positive integer)")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= HISTORY_PAGE_MAX:
            raise RpcError(INVALID_PARAMS, f"limit must be from 1 to {HISTORY_PAGE_MAX}")
        if conn is None:
            raise RpcError(INVALID_PARAMS, "history.load needs a connection")
        if self._history_loads >= MAX_HISTORY_LOADS:
            raise RpcError(BUSY, "busy loading history; try again shortly")
        self._history_loads += 1
        try:
            async with self.append_lock:
                if chat is None:
                    page = await self.projects.history(thread, before, limit)
                else:
                    messages, older = await asyncio.to_thread(self.store.history, chat, before, limit)
                    page = {"chat": chat, "before": before, "messages": messages, "next": older}
                conn.enqueue(event_frame("history.page", page))
        finally:
            self._history_loads -= 1
        return {}

    def agent_info(self) -> dict[str, Any]:
        """``hello``'s ``agent``: the profile as it is now, the avatar with a fresh download link."""
        info: dict[str, Any] = {"name": self._profile_name}
        model = self._configured_model()
        if model:
            info["model"] = model
        info["avatar"] = self._avatar_with_link()
        info["avatar_clips"] = self._clips_with_links()
        return info

    # ── the agent's profile ────────────────────────────────────────────────────────────────────

    async def _load_profile(self) -> None:
        store = self.store
        self._profile_name = await asyncio.to_thread(store.meta, "profile_name") or AGENT_NAME
        avatar_id = await asyncio.to_thread(store.meta, "profile_avatar")
        stored = await asyncio.to_thread(store.file, avatar_id) if avatar_id else None
        if stored is not None and os.path.isfile(stored.path):
            if not self._avatar_copy.is_file():
                key = from_b64url(stored.description["key"])
                jpeg = decrypt_file(key, await asyncio.to_thread(Path(stored.path).read_bytes))
                await asyncio.to_thread(self._write_avatar_copy, jpeg)
            self._avatar = stored.description
            self._avatar_digest = await asyncio.to_thread(store.meta, "profile_avatar_digest") or ""
            self._avatar_updated_at = await asyncio.to_thread(store.meta, "profile_avatar_updated_at") or ""
        else:
            self._avatar, self._avatar_digest, self._avatar_updated_at = None, "", ""
        self._clips = {}
        for name, kept in json.loads(await asyncio.to_thread(store.meta, "profile_clips") or "{}").items():
            stored = await asyncio.to_thread(store.file, kept["id"])
            if self._avatar is not None and stored is not None and os.path.isfile(stored.path):
                self._clips[name] = {"file": stored.description, "digest": kept["digest"]}

    @property
    def _avatar_copy(self) -> Path:
        """The still in plain JPEG, for the agent to read or hand to its tools (the stored file is
        encrypted)."""
        return self.state_dir / "avatar.jpg"

    def _write_avatar_copy(self, jpeg: bytes) -> None:
        partial = self._avatar_copy.with_suffix(".partial")
        partial.write_bytes(jpeg)
        os.replace(partial, self._avatar_copy)  # a reader never sees half a picture

    def _avatar_with_link(self) -> Optional[dict[str, Any]]:
        return self._with_links([self._avatar])[0] if self._avatar is not None else None

    def _clips_with_links(self) -> dict[str, dict[str, Any]]:
        names = sorted(self._clips)
        return dict(zip(names, self._with_links([self._clips[name]["file"] for name in names])))

    def profile_view(self) -> dict[str, Any]:
        """What the agent sees of its profile (``aleph_get_profile``)."""
        avatar = None
        if self._avatar is not None:
            avatar = {"width": self._avatar.get("width"), "height": self._avatar.get("height"),
                      "updated_at": self._avatar_updated_at, "path": str(self._avatar_copy)}
        return {"name": self._profile_name, "avatar": avatar, "avatar_clips": sorted(self._clips)}

    async def update_profile(self, *, name: Optional[str] = None, avatar: Optional[Avatar] = None,
                             reset_avatar: bool = False,
                             clips: Optional[dict[str, Optional[Clip]]] = None) -> dict[str, Any]:
        """Apply a validated change (on the gateway's loop) and log ``agent.profile`` if anything
        changed. Returns the profile view plus ``changed``. ``clips`` maps a clip's name to its new
        form, or None to remove it. A new avatar removes every clip first; clips without an avatar
        are a ``ProfileError``, with nothing changed."""
        clips = clips or {}
        async with self._profile_lock:
            if any(clips.values()) and avatar is None and (self._avatar is None or reset_avatar):
                raise ProfileError("clips need an avatar: set one first or in the same call.")
            store = self.store
            changed: list[str] = []
            old_avatar_id = self._avatar.get("id") if self._avatar is not None else None
            old_clips = dict(self._clips)
            if name is not None and name != self._profile_name:
                await asyncio.to_thread(store.set_meta, "profile_name", name)
                self._profile_name = name
                changed.append("name")
            if avatar is not None and avatar.digest != self._avatar_digest:
                description = await self._store_profile_file(avatar.jpeg, "avatar.jpg", "image/jpeg", "image",
                                                             width=avatar.width, height=avatar.height)
                await asyncio.to_thread(self._write_avatar_copy, avatar.jpeg)
                updated_at = now_iso()
                for key_name, value in (("profile_avatar", description["id"]), ("profile_avatar_digest", avatar.digest),
                                        ("profile_avatar_updated_at", updated_at)):
                    await asyncio.to_thread(store.set_meta, key_name, value)
                self._avatar, self._avatar_digest, self._avatar_updated_at = description, avatar.digest, updated_at
                changed.append("avatar")
            elif reset_avatar and self._avatar is not None:
                for key_name in ("profile_avatar", "profile_avatar_digest", "profile_avatar_updated_at"):
                    await asyncio.to_thread(store.set_meta, key_name, "")
                self._avatar, self._avatar_digest, self._avatar_updated_at = None, "", ""
                await asyncio.to_thread(self._avatar_copy.unlink, missing_ok=True)
                changed.append("avatar")
            if "avatar" in changed:
                self._clips = {}
            for clip_name, clip in clips.items():
                if clip is None:
                    self._clips.pop(clip_name, None)
                elif self._clips.get(clip_name, {}).get("digest") != clip.digest:
                    description = await self._store_profile_file(clip.mp4, f"{clip_name}.mp4", "video/mp4", "video",
                                                                 width=AVATAR_SIDE, height=AVATAR_SIDE)
                    self._clips[clip_name] = {"file": description, "digest": clip.digest}
            if {n: c["digest"] for n, c in self._clips.items()} != {n: c["digest"] for n, c in old_clips.items()}:
                await asyncio.to_thread(store.set_meta, "profile_clips", json.dumps(
                    {n: {"id": c["file"]["id"], "digest": c["digest"]} for n, c in self._clips.items()}))
                changed.append("avatar_clips")
            if "avatar" in changed and old_avatar_id:
                await asyncio.to_thread(store.delete_file, old_avatar_id)
            for clip_name, old in old_clips.items():
                if self._clips.get(clip_name, {}).get("file") is not old["file"]:
                    await asyncio.to_thread(store.delete_file, old["file"]["id"])
            if changed:
                # Not a message: logged so every device catches up, never pushed.
                await self._log("agent.profile", {"name": self._profile_name, "avatar": self._avatar_with_link(),
                                                  "avatar_clips": self._clips_with_links(), "changed": changed,
                                                  "at": now_iso()})
                logger.info("Aleph: the agent changed its %s", " and ".join(changed))
            return {**self.profile_view(), "changed": changed}

    async def _store_profile_file(self, data: bytes, name: str, mime: str, kind: str, *, width: int,
                                  height: int) -> dict[str, Any]:
        """Encrypt and keep one of the profile's files; its description, without a url."""
        file_id = f"f_{uuid.uuid4().hex}"
        key, ciphertext = encrypt_file(data)
        dest = self.store.files_dir / f"{file_id}.bin"
        await asyncio.to_thread(dest.write_bytes, ciphertext)
        description = {"id": file_id, "name": name, "mime": mime, "kind": kind, "size": len(data), "width": width,
                       "height": height, "key": b64url(key)}
        await asyncio.to_thread(self.store.add_file, description, str(dest), None)
        return description

    @staticmethod
    def _configured_model() -> str:
        try:
            from hermes_cli.config import load_config
            model = (load_config() or {}).get("model") or {}
            if isinstance(model, dict):
                return str(model.get("default") or model.get("model") or "")
            return str(model or "")
        except Exception:
            return ""

    # ── calls ──────────────────────────────────────────────────────────────────────────────────

    async def handle_call(self, method: str, params: dict[str, Any], conn: Optional[Connection] = None) -> Any:
        if method == "push.register":
            if conn is None or not conn.device_id:
                raise RpcError(INVALID_PARAMS, "push.register needs a paired device")
            await self._register_push(conn, params)
            return {}
        if method == "message.send":
            if "thread" in params:
                return {"seq": await self.projects.send(params)}
            return {"seq": await self._accept_user_message(params)}
        if method == "message.delete":
            return {"seq": await self._delete_call(params)}
        if method == "chat.stop":
            await self._stop(self._chat_param(params))
            return {}
        if method == "chat.create":
            return {"seq": await self._create_chat(params)}
        if method == "chat.delete":
            return {"seq": await self._delete_chat_call(params)}
        if method == "chat.rename":
            return {"seq": await self._rename_chat(params)}
        if method == "approval.respond":
            await self._respond_approval(params)
            return {}
        if method == "clarify.respond":
            await self._respond_clarify(params)
            return {}
        if method == "file.ticket":
            return await self._file_ticket(params)
        if method == "history.load":
            return await self.load_history(params, conn)
        if method == "activity.list":
            return await self.list_activity(params)
        if method == "reaction.set":
            return {"seq": await self._user_reaction(params)}
        if method in SCHEDULE_CALLS:
            if self._schedule is None:
                raise RpcError(INVALID_PARAMS, "scheduled tasks are not available")
            try:
                return await self._schedule.call(method, params)
            except ScheduleError as exc:
                raise RpcError(INVALID_PARAMS, str(exc)) from exc
        if method in self.projects.calls:
            return await self.projects.calls[method](params)
        if method in self.projects.connection_calls:
            return await self.projects.connection_calls[method](params, conn)
        if method == "ping":
            return {}
        raise RpcError(METHOD_NOT_FOUND, f"method not found: {method}")

    async def _accept_user_message(self, params: dict[str, Any]) -> int:
        chat = self._chat_param(params)
        message_id = params.get("id")
        if not isinstance(message_id, str) or not message_id.strip() or len(message_id) > 128:
            raise RpcError(INVALID_PARAMS, "id must be a non-empty string")
        text = params.get("text") or ""
        if not isinstance(text, str) or len(text) > MAX_TEXT_CHARS:
            raise RpcError(INVALID_PARAMS, "text must be a string")
        uploads = params.get("attachments") or []
        if not isinstance(uploads, list) or len(uploads) > MAX_ATTACHMENTS or not all(
                isinstance(item, dict) for item in uploads):
            raise RpcError(INVALID_PARAMS, "attachments must be a list of {id, ticket, key, name, mime}")
        reply_to = params.get("reply_to")
        if reply_to is not None and not isinstance(reply_to, str):
            raise RpcError(INVALID_PARAMS, "reply_to must be a message id or null")
        location = clean_location(params.get("location"))
        async with self._intake_lock:
            existing = await asyncio.to_thread(self.store.message, message_id)
            deleted = None if existing is not None else await asyncio.to_thread(self.store.deletion, message_id)
            if deleted is not None:
                return deleted  # a resend of a message the person has since deleted stays deleted
            if existing is not None:
                if existing.sender != "user" or existing.chat != chat:
                    raise RpcError(INVALID_PARAMS, "id belongs to another message")
                # A resend after a lost answer: answer as the first time; hand it over if the first
                # attempt was logged but never reached the gateway.
                self._dedup.is_duplicate(message_id)
                if not existing.dispatched:
                    await self._dispatch_user_message(chat, message_id, existing.text, existing.attachments,
                                                      reply_to, await self._logged_location(existing.seq))
                return existing.seq
            if not text.strip() and not uploads and location is None:
                raise RpcError(INVALID_PARAMS, "a message needs text, attachments or a location")
            attachments = await self._take_uploads(uploads)
            self._dedup.is_duplicate(message_id)
            payload = {"chat": chat, "id": message_id, "sender": "user", "text": text,
                       "attachments": self._with_links(attachments)}
            if location is not None:
                payload["location"] = location
            quoted = await self._reply_snapshot(chat, reply_to)
            if quoted is not None:
                payload["reply_to"] = quoted
            payload["created_at"] = now_iso()
            await self._cut_reply(chat)
            event = await self._log("message.new", payload, message={
                "id": message_id, "sender": "user", "kind": "text", "text": text, "attachments": attachments})
            await self._dispatch_user_message(chat, message_id, text, attachments, reply_to, location)
            return event.seq

    async def _reply_snapshot(self, chat: str, reply_to: Any) -> Optional[dict[str, Any]]:
        """The quote a message carries: a snapshot of ``reply_to`` taken now, or None when that id is
        no message of this chat (never sent, deleted, pruned, or in another chat)."""
        if not isinstance(reply_to, str) or not reply_to:
            return None
        quoted = await asyncio.to_thread(self.store.message, reply_to)
        if quoted is None or quoted.chat != chat:
            return None
        location = None if quoted.attachments else await self._logged_location(quoted.seq)
        return replies.snapshot(quoted.id, quoted.sender, quoted.text, quoted.attachments, location)

    async def _logged_location(self, seq: int) -> Optional[dict[str, Any]]:
        """The location a logged message carried (for handing over a resend that never reached the
        gateway)."""
        events = await asyncio.to_thread(self.store.events_after, seq - 1, until=seq)
        return events[0].payload.get("location") if events else None

    async def _dispatch_user_message(self, chat: str, message_id: str, text: str, attachments: list[dict[str, Any]],
                                     reply_to: Optional[str], location: Optional[dict[str, Any]] = None) -> None:
        media_urls, media_types, media_names, inlined, injected = [], [], [], [], []
        message_type = MessageType.TEXT
        for description in attachments:
            stored = await asyncio.to_thread(self.store.file, str(description.get("id")))
            if stored is None or not stored.agent_path:
                continue
            name = str(description.get("name") or "")
            mime = str(description.get("mime") or "application/octet-stream")
            media_urls.append(stored.agent_path)
            media_types.append(mime)
            media_names.append(name)
            content = await asyncio.to_thread(_inline_text, stored.agent_path, name, mime,
                                              str(description.get("kind") or "file"))
            # The gateway words its note by this flag: "included below" only when it really is.
            inlined.append(content is not None)
            if content is not None:
                injected.append(f"[Content of {name or 'the file'}]:\n{content}")
            if message_type == MessageType.TEXT:
                message_type = _media_message_type(str(description.get("kind") or "file"))
        if injected:
            text = "\n\n".join(injected + ([text] if text.strip() else []))
        if location is not None:
            text = location_note(location, text)
            if message_type == MessageType.TEXT:
                message_type = MessageType.LOCATION
        reacted = await self._take_pending_reactions(chat)
        if reacted:
            text = f"{reacted}\n\n{text}" if text.strip() else reacted
        source = self._source(chat)
        event = MessageEvent(source=source, text=text, message_type=message_type, message_id=message_id,
                             media_urls=media_urls, media_types=media_types, media_text_inlined=inlined,
                             media_filenames=media_names)
        if reply_to:
            replied = await asyncio.to_thread(self.store.message, reply_to)
            if replied is not None and replied.chat == chat:
                event.reply_to_message_id = reply_to
                event.reply_to_text = replied.text
                event.reply_to_is_own_message = replied.sender == "agent"
        # Recorded before the hand-off: a turn may start (and send its receipt) inside it.
        self._last_user_message[chat] = message_id
        await asyncio.to_thread(self.store.set_meta, f"last_user_message:{chat}", message_id)
        await self.handle_message(event)
        await asyncio.to_thread(self.store.mark_dispatched, message_id)

    def _source(self, chat: str):
        """The gateway's source for a chat: a DM keyed by its id, so each chat is a session of its own."""
        side = self._chats.get(chat)
        name = (side.title or "Side chat") if side is not None else CHAT_NAME
        return self.build_source(chat_id=chat, chat_name=name, chat_type="dm", user_id=OWNER_ID, user_name=OWNER_NAME)

    async def _command(self, chat: str, command: str) -> None:
        """A slash command of the gateway's own for a chat (not logged as a message)."""
        await self.handle_message(MessageEvent(source=self._source(chat), text=command,
                                               message_type=MessageType.COMMAND,
                                               message_id=f"{command.strip('/')}-{uuid.uuid4().hex}"))

    async def _stop(self, chat: str) -> None:
        """``chat.stop``: the gateway's own ``/stop`` for that chat."""
        await self._command(chat, "/stop")

    # ── chats ──────────────────────────────────────────────────────────────────────────────────

    def _exists(self, chat: str) -> bool:
        return chat == CHAT_ID or chat in self._chats

    def _chat_param(self, params: dict[str, Any], key: str = "chat") -> str:
        """A call's chat: ``main`` or a side chat that exists."""
        chat = params.get(key)
        if not isinstance(chat, str) or not chat:
            raise RpcError(INVALID_PARAMS, f"{key} is required: main or a side chat's id")
        if not self._exists(chat):
            raise RpcError(INVALID_PARAMS, "no chat with that id")
        return chat

    def _outbound_chat(self, chat_id: Any) -> Optional[str]:
        """Where the gateway's send goes, or None for a chat that no longer exists."""
        chat = str(chat_id or CHAT_ID)
        if self._exists(chat):
            return chat
        if chat not in self._deleted_chats:
            logger.warning("Aleph: dropped a send to unknown chat %r", chat)
        return None

    async def _create_chat(self, params: dict[str, Any]) -> int:
        """``chat.create {id, title?}``: open a side chat; the same id again answers as the first time."""
        chat_id, title = params.get("id"), params.get("title")
        if not isinstance(chat_id, str) or not chat_id.strip() or len(chat_id) > MAX_CHAT_ID:
            raise RpcError(INVALID_PARAMS, "id must be a non-empty string")
        if chat_id == CHAT_ID:
            raise RpcError(INVALID_PARAMS, "main always exists")
        if title is not None:
            if not isinstance(title, str):
                raise RpcError(INVALID_PARAMS, "title must be a string or null")
            title = _chat_title(title) or None
        async with self._chat_lock, self.append_lock:
            chat, event = await asyncio.to_thread(self.store.create_chat, chat_id, title, now_iso())
            if chat.deleted_seq is not None:
                raise RpcError(INVALID_PARAMS, "that chat was deleted")
            self._chats[chat.id] = chat
            if event is not None:
                self._broadcast(event)
                logger.info("Aleph: opened side chat %s", chat.id)
        return chat.created_seq

    async def _rename_chat(self, params: dict[str, Any]) -> Optional[int]:
        """``chat.rename {id, title}``: the person names a side chat. The title is theirs from then on:
        Hermes's own titles for it no longer reach the chat (``_retitle``). None when it is unchanged."""
        chat_id, title = params.get("id"), params.get("title")
        if chat_id == CHAT_ID:
            raise RpcError(INVALID_PARAMS, "main has no title")
        if not isinstance(chat_id, str) or not chat_id:
            raise RpcError(INVALID_PARAMS, "id is required")
        if not isinstance(title, str) or not (title := _chat_title(title)):
            raise RpcError(INVALID_PARAMS, "title must be a non-empty string")
        async with self._chat_lock:
            chat = self._chats.get(chat_id)
            if chat is None:
                raise RpcError(INVALID_PARAMS, "no chat with that id")
            await asyncio.to_thread(self._title_session, chat_id, title)
            await asyncio.to_thread(self.store.set_chat_title, chat_id, title, by_person=True)
            if chat.title == title:
                return None
            self._chats[chat_id] = dataclasses.replace(chat, title=title)
            return (await self._log("chat.update", {"chat": chat_id, "title": title})).seq

    def _title_session(self, chat_id: str, title: str) -> None:
        """Make ``title`` the chat's Hermes session title at the person's authority (``/title``'s), so the
        title generator leaves the session alone too. Hermes titles are unique across sessions: a taken
        one gets the next ``#N``, its text cut so the whole stays within the length. Best effort: the chat's own title, which is what the phone shows, does
        not depend on it."""
        store = getattr(self, "_session_store", None)
        db = getattr(store, "_db", None)
        if store is None or db is None:
            return
        try:
            from hermes_state import SessionDB
            source = self._source(chat_id)
            session_id = store.get_or_create_session(source, touch_activity=False).session_id
            if db.get_session_title(session_id) is None:
                with contextlib.suppress(Exception):  # the row may exist already, untitled
                    db.create_session(session_id=session_id, source=self.platform.value, user_id=source.user_id,
                                      chat_id=source.chat_id, chat_type=source.chat_type)
            name = SessionDB.sanitize_title(title)
            try:
                db.set_session_title(session_id, name)
            except ValueError:  # another session has that title: the next "#N", cut to fit
                base, number = db.get_next_title_in_lineage(name).rsplit(" #", 1)
                suffix = f" #{number}"
                db.set_session_title(session_id, base[:SessionDB.MAX_TITLE_LENGTH - len(suffix)].rstrip() + suffix)
        except Exception:
            logger.warning("Aleph: naming side chat %s's session failed", chat_id, exc_info=True)

    async def _delete_chat_call(self, params: dict[str, Any]) -> int:
        chat_id = params.get("id")
        if chat_id == CHAT_ID:
            raise RpcError(INVALID_PARAMS, "main cannot be deleted")
        if not isinstance(chat_id, str) or not chat_id:
            raise RpcError(INVALID_PARAMS, "id is required")
        known = await asyncio.to_thread(self.store.chat, chat_id)
        if known is None:
            raise RpcError(INVALID_PARAMS, "no chat with that id")
        if known.deleted_seq is not None:
            return known.deleted_seq  # a resend after a lost answer
        return await self.delete_chat(chat_id)

    async def delete_chat(self, chat_id: str) -> int:
        """End a side chat's session (the gateway's ``/new``) and drop it: its events, messages, steps
        and files; logs ``chat.delete``."""
        async with self._chat_lock:
            if chat_id not in self._chats:
                known = await asyncio.to_thread(self.store.chat, chat_id)
                return known.deleted_seq if known is not None and known.deleted_seq is not None else 0
            source = self._source(chat_id)
            self._chats.pop(chat_id)
            self._deleted_chats.add(chat_id)
            self._clear_draft(chat_id)
            self._set_typing(chat_id, active=False)
            self._open_steps.pop(chat_id, None)
            self._activity_status.pop(chat_id, None)
            self._turn_message.pop(chat_id, None)
            self._last_user_message.pop(chat_id, None)
            self._last_receipt.pop(chat_id, None)
            self._options.pop(chat_id, None)
            if self._pending_reactions.pop(chat_id, None) is not None:
                await self._save_pending_reactions()
            for cards in (self._approvals, self._clarifies):
                for card_id in [k for k, card in cards.items() if card.get("chat") == chat_id]:
                    cards.pop(card_id, None)
            try:
                await self.handle_message(MessageEvent(source=source, text="/new", message_type=MessageType.COMMAND,
                                                       message_id=f"new-{uuid.uuid4().hex}"))
            except Exception:
                logger.warning("Aleph: ending side chat %s's session failed", chat_id, exc_info=True)
            async with self.append_lock:
                event = await asyncio.to_thread(self.store.delete_chat, chat_id)
                self._broadcast(event)
            logger.info("Aleph: deleted side chat %s", chat_id)
            return event.seq

    async def _sweep_idle_chats(self) -> None:
        """Delete the side chats nobody has written in for ``side_chat_idle_days``, hourly."""
        while True:
            try:
                if self._store is None:
                    return
                cutoff = time.time() - self.side_chat_idle_days * 86400
                for chat_id in await asyncio.to_thread(self.store.idle_chats, cutoff):
                    if chat_id not in self._typing and chat_id not in self._open_steps:  # not mid-turn
                        logger.info("Aleph: side chat %s was idle for %d days", chat_id, self.side_chat_idle_days)
                        await self.delete_chat(chat_id)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.debug("Aleph: idle chat sweep failed", exc_info=True)
            await asyncio.sleep(IDLE_SWEEP_SECONDS)

    def on_session_title(self, source: Any, title: str, title_source: str) -> None:
        """Hermes named a session (on the agent's thread): a side chat's title, logged as ``chat.update``.
        ``main`` has none."""
        chat = str(getattr(source, "chat_id", "") or "")
        title = _chat_title(str(title or ""))
        if chat and chat != CHAT_ID and title:
            self._on_loop(lambda: asyncio.ensure_future(self._retitle(chat, title)))

    async def _retitle(self, chat_id: str, title: str) -> None:
        async with self._chat_lock:
            chat = self._chats.get(chat_id)
            if chat is None or chat.title == title or self._store is None:
                return
            if await asyncio.to_thread(self.store.renamed_by_person, chat_id):
                return  # the person's name stands (a new session in the chat titles itself anew)
            await asyncio.to_thread(self.store.set_chat_title, chat_id, title)
            self._chats[chat_id] = dataclasses.replace(chat, title=title)
            await self._log("chat.update", {"chat": chat_id, "title": title})

    # ── receipts ───────────────────────────────────────────────────────────────────────────────

    async def on_processing_start(self, event: MessageEvent) -> None:
        """A turn started on the person's input: everything they sent so far is being read."""
        source = getattr(event, "source", None)
        if getattr(source, "platform", None) != self.platform:
            return
        chat = str(getattr(source, "chat_id", "") or CHAT_ID)
        # The steps of this turn answer the newest of the person's messages (none for a cron run).
        internal = getattr(event, "internal", False)
        self._turn_message[chat] = None if internal else self._last_user_message.get(chat)
        if internal or not self._exists(chat) or self._store is None:
            return
        await self._read_up_to_latest(chat)

    async def _read_up_to_latest(self, chat: str) -> None:
        """A receipt up to the person's latest message in ``chat``, unless one already covers it."""
        target = self._last_user_message.get(chat)
        if not target or target == self._last_receipt.get(chat):
            return
        if await asyncio.to_thread(self.store.user_message_seq, target) is None:
            return
        self._last_receipt[chat] = target
        await asyncio.to_thread(self.store.set_meta, f"last_receipt:{chat}", target)
        await self._log("receipt", {"chat": chat, "read_up_to": target, "at": now_iso()})

    async def on_processing_complete(self, event: MessageEvent, outcome: Any) -> None:
        source = getattr(event, "source", None)
        if getattr(source, "platform", None) != self.platform:
            return
        chat = str(getattr(source, "chat_id", "") or CHAT_ID)
        self._clear_draft(chat)
        self._options.pop(chat, None)  # the turn sent no text after them
        await self._close_open_steps(chat)
        self._set_typing(chat, active=False)

    # ── outbound text ──────────────────────────────────────────────────────────────────────────

    async def send(self, chat_id: str, content: str, reply_to: Optional[str] = None,
                   metadata: Optional[dict[str, Any]] = None) -> SendResult:
        if self._store is None:
            return SendResult(success=False, error="Aleph is not connected", retryable=True)
        meta = metadata or {}
        kind = "tool" if meta.get("_tool_progress") else "system" if meta.get("_interim_send") else "text"
        return await self._send_message(chat_id, content or "", [], kind=kind, reply_to=reply_to)

    async def _send_message(self, chat_id: Any, text: str, attachments: list[dict[str, Any]], *,
                            kind: str = "text", reply_to: Optional[str] = None) -> SendResult:
        chat = self._outbound_chat(chat_id)
        if chat is None:
            # A deleted chat: the reply has nowhere to go (not an error the gateway should retry).
            return SendResult(success=True, message_id=None)
        try:
            if kind != "text":
                return SendResult(success=True, message_id=await self._log_agent_message(chat, text, attachments,
                                                                                         kind=kind))
            return SendResult(success=True, message_id=await self._send_reply(chat, text, attachments, reply_to))
        except Exception as exc:
            logger.error("Aleph: logging an outbound message failed: %s", exc)
            return SendResult(success=False, error=str(exc))

    async def _send_reply(self, chat: str, text: str, attachments: list[dict[str, Any]],
                          reply_to: Optional[str]) -> Optional[str]:
        """A reply's text, as the bubbles its ``<message_break/>`` markers make. The parts its draft
        already logged while it streamed stand (re-worded or dropped if the final text differs); the
        rest are logged in order, the first completing the open draft and the last carrying the files
        and the turn's options. Only a reply does this: a notice the gateway sends meanwhile (a busy
        ack, "stopped") comes marked interim, as kind "system", and leaves the draft alone."""
        run = self._bubbles.pop(chat, None)
        logged = run.parts if run is not None else []
        parts = [part for part in bubbles.cut(bubbles.split(text), run.cuts if run is not None else []) if part]
        for (message_id, was), now in zip(logged, parts):
            # A part the person deleted meanwhile stays deleted.
            if was != now and await asyncio.to_thread(self.store.message, message_id) is not None:
                await self._log("message.edit", {"chat": chat, "id": message_id, "text": now})
        for message_id, _was in logged[len(parts):]:
            await self._delete(message_id)
        fresh = parts[len(logged):] or ([""] if attachments else [])
        open_draft = self._open_draft.pop(chat, None)
        if open_draft is not None:
            self._end_draft(open_draft[0])
        if not fresh:
            if open_draft is not None:
                self._live("draft.clear", {"chat": chat, "draft_id": open_draft[0]})
            return logged[-1][0] if logged else None
        options = self._options.pop(chat, None)
        last_id = None
        for index, part in enumerate(fresh):
            extra: dict[str, Any] = {}
            if index == 0 and open_draft is not None:
                extra["draft_id"] = open_draft[0]  # the part's real message replaces its draft
            elif index == 0 and not logged and reply_to and str(reply_to) != self._last_user_message.get(chat):
                # The gateway anchors every reply to the message that started the turn; answering the
                # person's latest message needs no quote, and neither does a reply that takes over its
                # draft (it stands where the draft streamed, under that message). Anything else it names
                # (an earlier message, one the person sent after the turn began) is quoted.
                quoted = await self._reply_snapshot(chat, str(reply_to))
                if quoted is not None:
                    extra["reply_to"] = quoted
            last = index == len(fresh) - 1
            if last and options:
                extra["options"] = options
            last_id = await self._log_agent_message(chat, part, attachments if last else [], extra=extra)
        return last_id

    async def _log_agent_message(self, chat: str, text: str, attachments: list[dict[str, Any]], *,
                                 kind: str = "text", extra: Optional[dict[str, Any]] = None,
                                 message_id: Optional[str] = None) -> str:
        message_id = message_id or str(uuid.uuid4())
        payload: dict[str, Any] = {"chat": chat, "id": message_id, "sender": "agent", "text": text,
                                   "attachments": self._with_links(attachments), "created_at": now_iso()}
        if kind != "text":
            payload["kind"] = kind
        payload.update(extra or {})
        await self._log("message.new", payload, message={
            "id": message_id, "sender": "agent", "kind": kind, "text": text, "attachments": attachments})
        return message_id

    def set_options(self, chat: str, options: list[str]) -> None:
        """``aleph_options``: the choices ride on the turn's next reply in ``chat`` (its last part)."""
        self._options[chat] = list(options)

    async def edit_message(self, chat_id: str, message_id: str, content: str, *, finalize: bool = False,
                           metadata: Optional[dict[str, Any]] = None) -> SendResult:
        if self._store is None:
            return SendResult(success=False, error="Aleph is not connected", retryable=True)
        stored = await asyncio.to_thread(self.store.message, str(message_id))
        if stored is None or stored.sender != "agent":
            return SendResult(success=False, error="unknown message")
        if stored.text != content:
            await self._log("message.edit", {"chat": stored.chat, "id": stored.id, "text": content})
        return SendResult(success=True, message_id=stored.id)

    async def delete_message(self, chat_id: str, message_id: str) -> bool:
        if self._store is None:
            return False
        stored = await asyncio.to_thread(self.store.message, str(message_id))
        if stored is None or stored.sender != "agent":
            return False
        return await self._delete(stored.id) is not None

    async def _delete_call(self, params: dict[str, Any]) -> int:
        """``message.delete {id, attachment?}``: the person deletes a message of a chat, theirs or
        the agent's, or one attachment of it."""
        message_id, attachment = params.get("id"), params.get("attachment")
        if not isinstance(message_id, str) or not message_id:
            raise RpcError(INVALID_PARAMS, "id must be a message id")
        if attachment is not None and (not isinstance(attachment, str) or not attachment):
            raise RpcError(INVALID_PARAMS, "attachment must be a file id of that message")
        stored = await asyncio.to_thread(self.store.message, message_id)
        if stored is not None and stored.chat != CHAT_ID and stored.chat not in self._chats:
            raise RpcError(INVALID_PARAMS, "no message of a chat with that id")  # a project's prompt
        event = await self._delete(message_id, attachment)
        if event is None:
            raise RpcError(INVALID_PARAMS, "no message with that id" if attachment is None
                           else "no such attachment on that message")
        return event.seq

    async def _delete(self, message_id: str, attachment: Optional[str] = None) -> Optional[LoggedEvent]:
        """Delete a message or one attachment of it (``AlephStore.delete_message``), broadcast the
        event the first time, and remove its files. None when there is no such message or attachment."""
        async with self.append_lock:
            done = await asyncio.to_thread(self.store.delete_message, message_id, attachment)
            if done is None:
                return None
            event, paths, new = done
            if new:
                self._broadcast(event)
        for path in paths:
            await asyncio.to_thread(Path(path).unlink, missing_ok=True)
        return event

    # ── drafts ─────────────────────────────────────────────────────────────────────────────────

    def supports_draft_streaming(self, chat_type: Optional[str] = None, metadata: Optional[dict[str, Any]] = None,
                                 chat_id: Optional[str] = None) -> bool:
        return True

    async def send_draft(self, chat_id: str, draft_id: int, content: str,
                         metadata: Optional[dict[str, Any]] = None) -> SendResult:
        """The reply so far. Each part a ``<message_break/>`` closes is logged as its message at once,
        completing the draft it streamed in; the part still being written streams under a draft of its
        own."""
        chat = self._outbound_chat(chat_id)
        if chat is None:
            return SendResult(success=True)
        base = self._draft_wire_ids.get(draft_id)
        if base is None:
            # Wire ids are unique across restarts (the consumer's counter starts over).
            base = self._draft_wire_ids[draft_id] = f"{self._draft_prefix}-{draft_id}"
            if len(self._draft_wire_ids) > 512:
                for stale in list(self._draft_wire_ids)[:256]:
                    self._draft_wire_ids.pop(stale, None)
        run = self._bubbles.get(chat)
        if run is None or run.base != base:
            if base in self._ended_drafts:
                return SendResult(success=True)  # its message already landed, or its turn dropped it
            run = self._bubbles[chat] = _BubbleRun(base)
        # A segment after a tool call opens with blank lines the final message does not have.
        closed, writing = bubbles.split_streaming(content or "")
        run.streamed = [*closed, writing] if writing else closed
        pieces = bubbles.cut(run.streamed, run.cuts)
        done, tip = (pieces[:-1], pieces[-1]) if writing else (pieces, "")
        try:
            await self._log_parts(chat, run, done)
        except Exception as exc:
            logger.error("Aleph: logging a reply's part failed: %s", exc)
            return SendResult(success=False, error=str(exc))
        if not tip:
            return SendResult(success=True)
        wire_id = run.wire_id
        previous = self._open_draft.get(chat)
        if previous is not None and previous[0] != wire_id:
            self._live("draft.clear", {"chat": chat, "draft_id": previous[0]})
        self._open_draft[chat] = (wire_id, tip)
        self._live("draft", {"chat": chat, "draft_id": wire_id, "text": tip})
        return SendResult(success=True)

    async def _log_parts(self, chat: str, run: _BubbleRun, done: list[str]) -> None:
        """Log the reply's finished parts not logged yet, the first completing the open draft. Each
        is counted as logged before its event is written, so a frame meanwhile never logs it twice."""
        for part in [part for part in done if part][len(run.parts):]:
            wire_id, message_id = run.wire_id, str(uuid.uuid4())
            open_draft = self._open_draft.get(chat)
            extra = {"draft_id": wire_id} if open_draft is not None and open_draft[0] == wire_id else {}
            if extra:
                self._open_draft.pop(chat)
                self._end_draft(wire_id)
            run.parts.append((message_id, part))
            await self._log_agent_message(chat, part, [], extra=extra, message_id=message_id)

    async def _cut_reply(self, chat: str) -> None:
        """The person wrote while a reply streamed: what they saw of it becomes its message now, logged
        before theirs so it stays above it, and the reply goes on in a draft under their message."""
        run = self._bubbles.get(chat)
        if run is None or not run.streamed or chat not in self._open_draft:
            return
        run.cuts.append((len(run.streamed) - 1, run.streamed[-1]))
        await self._log_parts(chat, run, bubbles.cut(run.streamed, run.cuts)[:-1])

    async def abandon_open_draft(self, chat_id: str, content: str,
                                 metadata: Optional[dict[str, Any]] = None) -> SendResult:
        """The draft's turn died (/stop, /new, an error): the phone drops it."""
        self._clear_draft(str(chat_id or CHAT_ID))
        return SendResult(success=True)

    def _clear_draft(self, chat: str) -> None:
        self._bubbles.pop(chat, None)  # the parts it logged stand
        open_draft = self._open_draft.pop(chat, None)
        if open_draft is not None:
            self._end_draft(open_draft[0])
            self._live("draft.clear", {"chat": chat, "draft_id": open_draft[0]})

    def _end_draft(self, wire_id: str) -> None:
        self._ended_drafts[wire_id] = None
        if len(self._ended_drafts) > 512:
            for stale in list(self._ended_drafts)[:256]:
                self._ended_drafts.pop(stale, None)

    # ── typing ─────────────────────────────────────────────────────────────────────────────────

    async def send_typing(self, chat_id: str, metadata=None) -> None:
        chat = self._outbound_chat(chat_id)
        if chat is not None:
            self._set_typing(chat, active=True, status=self._activity_status.get(chat))

    async def stop_typing(self, chat_id: str) -> None:
        self._set_typing(str(chat_id or CHAT_ID), active=False)

    def set_status_text(self, chat_id: str, text: Optional[str]) -> None:
        """Hermes's live status is the Slack form ("is searching …"); Aleph words its status line
        itself from the tool activity (``on_tool_activity``), so this text is not shown."""
        super().set_status_text(chat_id, text)

    # ── reactions ──────────────────────────────────────────────────────────────────────────────

    async def _user_reaction(self, params: dict[str, Any]) -> int:
        """``reaction.set {message_id, emoji|null}``: log it; the agent hears of it with the next message."""
        message_id = params.get("message_id")
        if not isinstance(message_id, str) or not message_id:
            raise RpcError(INVALID_PARAMS, "message_id is required")
        if "emoji" not in params:
            raise RpcError(INVALID_PARAMS, "emoji is required (null takes the reaction back)")
        raw = params.get("emoji")
        if raw is not None and not reactions.is_single_emoji(raw):
            raise RpcError(INVALID_PARAMS, "emoji must be one emoji, or null")
        stored = await asyncio.to_thread(self.store.message, message_id)
        if stored is None:
            raise RpcError(INVALID_PARAMS, "no message with that id")
        event = await self._log("reaction", {"chat": stored.chat, "message_id": message_id, "by": "user",
                                             "emoji": raw, "at": now_iso()})
        if stored.sender == "agent":
            # The latest per message; a retraction drops it.
            pending = self._pending_reactions.setdefault(stored.chat, {})
            pending.pop(message_id, None)
            if raw is not None:
                pending[message_id] = raw
            await self._save_pending_reactions()
        return event.seq

    async def _save_pending_reactions(self) -> None:
        self._pending_reactions = {chat: pending for chat, pending in self._pending_reactions.items() if pending}
        await asyncio.to_thread(self.store.set_meta, "pending_reactions", json.dumps(self._pending_reactions))

    async def _take_pending_reactions(self, chat: str) -> str:
        """The note for the person's reactions in a chat since their last message there, which it
        then clears."""
        pending = self._pending_reactions.pop(chat, None)
        if not pending:
            return ""
        await self._save_pending_reactions()
        reacted = []
        for message_id, emoji in pending.items():
            stored = await asyncio.to_thread(self.store.message, message_id)
            if stored is not None:
                reacted.append((emoji, stored.text, bool(stored.attachments)))
        return reactions.note(reacted)

    async def react(self, emoji: Optional[str], *, chat: str = CHAT_ID, message_id: Optional[str] = None,
                    messages_back: int = 0) -> dict[str, Any]:
        """The agent reacts in a chat (``emoji`` None: takes its reaction back), by default to the
        person's latest message there; ``ValueError`` says what is wrong. Runs on the gateway's loop."""
        if not self._exists(chat):
            raise ValueError("this chat no longer exists")
        if message_id:
            stored = await asyncio.to_thread(self.store.message, message_id)
            if stored is None or stored.chat != chat:
                raise ValueError(f"there is no message {message_id!r} in the conversation")
        else:
            ids = await asyncio.to_thread(self.store.user_message_ids, chat, messages_back + 1)
            if len(ids) <= messages_back:
                raise ValueError("there is no message of the person's to react to yet" if not messages_back
                                 else f"the person has fewer than {messages_back + 1} messages")
            message_id = ids[messages_back]
        await self._log("reaction", {"chat": chat, "message_id": message_id, "by": "agent", "emoji": emoji,
                                     "at": now_iso()})
        return {"message_id": message_id, "emoji": emoji}

    async def _react_on_loop(self, chat_id: Any, emoji: Optional[str], message_id: Optional[str]) -> dict[str, Any]:
        """``send_message(action="react")`` calls from another loop; the log is the gateway loop's."""
        loop = self._loop
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        chat = str(chat_id or CHAT_ID)
        try:
            if loop is None or running is loop:
                result = await self.react(emoji, chat=chat, message_id=message_id)
            else:
                future = asyncio.run_coroutine_threadsafe(self.react(emoji, chat=chat, message_id=message_id), loop)
                result = await asyncio.wrap_future(future)
        except ValueError as exc:
            return {"success": False, "error": str(exc)}
        return {"success": True, **result}

    async def add_reaction(self, chat_id: str, emoji: str, message_id: Optional[str] = None) -> dict[str, Any]:
        """Hermes's ``send_message(action="react")``: react to a message (default: the person's latest)."""
        try:
            cleaned = reactions.clean_emoji(emoji)
        except ValueError as exc:
            return {"success": False, "error": str(exc)}
        if cleaned is None:
            return {"success": False, "error": "emoji is required; use action='unreact' to take a reaction back"}
        return await self._react_on_loop(chat_id, cleaned, message_id)

    async def remove_reaction(self, chat_id: str, message_id: Optional[str] = None) -> dict[str, Any]:
        """``send_message(action="unreact")``: take the agent's reaction back."""
        return await self._react_on_loop(chat_id, None, message_id)

    # ── activity ───────────────────────────────────────────────────────────────────────────────

    def on_tool_activity(self, source: Any, event: dict[str, Any]) -> None:
        """A tool started or finished in a turn this channel answers (the gateway's progress
        callback, on the agent's worker thread)."""
        chat = str(getattr(source, "chat_id", "") or CHAT_ID)
        if not self._exists(chat):
            return
        mode = str(event.get("live_status") or "full")
        tool = str(event.get("tool") or "")
        if event.get("type") == "tool.started":
            described = activity.describe(tool, event.get("args"), with_preview=mode == "full")
            if described is None:
                return  # looking tools up: no step, and the line stays on "Thinking…"
            name, summary, detail = described
            step = activity.new_step(chat, self._turn_message.get(chat), name, summary, detail, now_iso())
            show = mode != "off"
            self._on_loop(lambda: asyncio.ensure_future(self._step_started(chat, tool, step, show)))
        elif event.get("type") == "tool.completed":
            ok = not event.get("is_error")
            self._on_loop(lambda: asyncio.ensure_future(self._step_finished(chat, tool, ok)))

    async def _step_started(self, chat: str, tool: str, step: dict[str, Any], show: bool) -> None:
        if self._store is None or not self._exists(chat):
            return
        self._open_steps.setdefault(chat, []).append((tool, step))
        await asyncio.to_thread(self.store.add_step, step)
        self._live("activity", dict(step))
        if show:
            self._show_status(chat, step["summary"] + "…")

    async def _step_finished(self, chat: str, tool: str, ok: Optional[bool]) -> None:
        open_steps = self._open_steps.get(chat) or []
        # Pair by tool name, oldest first: the progress callback carries no call id.
        index = next((i for i, (raw, _) in enumerate(open_steps) if raw == tool), None)
        if index is None or self._store is None:
            return
        _, step = open_steps.pop(index)
        step.update({"finished_at": now_iso(), "ok": ok})
        await asyncio.to_thread(self.store.update_step, step)
        self._live("activity", dict(step))
        # Back to the most recent step still running, or to null (the phone shows "Thinking…").
        self._show_status(chat, open_steps[-1][1]["summary"] + "…" if open_steps else None)

    async def _close_open_steps(self, chat: str) -> None:
        """The turn ended with steps never reported finished (a stop, an error): they did not work."""
        for raw, _step in list(self._open_steps.get(chat) or []):
            await self._step_finished(chat, raw, False)
        self._open_steps.pop(chat, None)
        self._activity_status.pop(chat, None)

    def _show_status(self, chat: str, status: Optional[str]) -> None:
        self._activity_status[chat] = status
        if chat in self._typing and self._typing.get(chat) != status:
            self._set_typing(chat, active=True, status=status)

    async def list_activity(self, params: dict[str, Any]) -> dict[str, Any]:
        """``activity.list {chat?, before?, limit?}`` -> ``{steps, more}``, newest first; without
        ``chat``, every chat's."""
        chat = self._chat_param(params) if params.get("chat") is not None else None
        before, limit = params.get("before"), params.get("limit", 50)
        if before is not None and not isinstance(before, str):
            raise RpcError(INVALID_PARAMS, "before must be a step id")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 200:
            raise RpcError(INVALID_PARAMS, "limit must be from 1 to 200")
        steps, more = await asyncio.to_thread(self.store.steps, chat=chat, before=before, limit=limit)
        return {"steps": steps, "more": more}

    def _on_loop(self, fn) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            fn()
        else:
            loop.call_soon_threadsafe(fn)

    def _set_typing(self, chat: str, *, active: bool, status: Optional[str] = None) -> None:
        if active:
            if chat in self._typing and self._typing[chat] == status:
                return  # the 2s refresh repeats itself; the phone already shows it
            self._typing[chat] = status
            self._live("typing", self._typing_payload(chat, True, status))
        elif self._typing.pop(chat, "absent") != "absent":
            self._live("typing", self._typing_payload(chat, False))

    @staticmethod
    def _typing_payload(chat: str, active: bool, status: Optional[str] = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"chat": chat, "active": active}
        if active and status:
            payload["status"] = status
        return payload

    # ── approvals ──────────────────────────────────────────────────────────────────────────────

    async def _send_exec_approval_prompt(self, prompt: ExecApprovalPrompt) -> SendResult:
        if self._store is None:
            return SendResult(success=False, error="Aleph is not connected", retryable=True)
        request_id = prompt.request_id or uuid.uuid4().hex
        choices = [{"label": label, "choice": choice, "style": _APPROVAL_STYLES.get(style, "default")}
                   for label, choice, style in prompt.actions]
        chat = self._outbound_chat(prompt.chat_id)
        if chat is None:
            return SendResult(success=False, error="the chat was deleted")
        payload: dict[str, Any] = {"chat": chat, "request_id": request_id, "text": prompt.text, "choices": choices,
                                   "created_at": now_iso()}
        if prompt.command:
            payload["command"] = prompt.command
        self._approvals[request_id] = {"chat": chat, "session_key": prompt.session_key, "choices": prompt.choices,
                                       "card_request_id": prompt.request_id, "answered": False}
        await self._log("approval.request", payload)
        if prompt.request_id:
            self._observe_approval(prompt.session_key, request_id)
        return SendResult(success=True, message_id=request_id)

    def _observe_approval(self, session_key: str, request_id: str) -> None:
        """Log ``approval.resolved`` when the request ends some other way (timeout, ``/approve``)."""
        try:
            from tools.approval import observe_gateway_settle
        except ImportError:
            return
        loop = self._loop

        def settled(reason: str) -> None:  # runs on the agent's thread
            if loop is not None and not loop.is_closed():
                asyncio.run_coroutine_threadsafe(self._approval_settled(request_id, reason), loop)
        if not observe_gateway_settle(session_key, request_id, settled):
            # Already settled before the card went out.
            asyncio.ensure_future(self._approval_settled(request_id, "session_closed"))

    async def _approval_settled(self, request_id: str, reason: str) -> None:
        card = self._approvals.pop(request_id, None)
        if card is None or card.get("answered") or self._store is None:
            return
        by = "timeout" if reason == "timeout" else "other" if reason == "resolved" else "cancelled"
        await self._log("approval.resolved", {"chat": card["chat"], "request_id": request_id, "choice": None, "by": by})

    async def _respond_approval(self, params: dict[str, Any]) -> None:
        request_id, choice = params.get("request_id"), params.get("choice")
        if not isinstance(request_id, str) or not isinstance(choice, str):
            raise RpcError(INVALID_PARAMS, "request_id and choice are required")
        card = self._approvals.get(request_id)
        if card is None:
            await self.projects.respond_approval(request_id, choice)
            return
        if choice not in card["choices"]:
            raise RpcError(INVALID_PARAMS, "choice is not one the request offered",
                           {"choices": list(card["choices"])})
        from tools.approval import resolve_gateway_approval_card
        card["answered"] = True
        resolved = resolve_gateway_approval_card(card["session_key"], choice, card["card_request_id"])
        self._approvals.pop(request_id, None)
        chat = card["chat"]
        if resolved:
            await self._log("approval.resolved", {"chat": chat, "request_id": request_id, "choice": choice, "by": "user"})
        else:
            await self._log("approval.resolved", {"chat": chat, "request_id": request_id, "choice": None, "by": "timeout"})

    # ── clarify ────────────────────────────────────────────────────────────────────────────────

    async def send_clarify(self, chat_id: str, question: str, choices: Optional[list], clarify_id: str,
                           session_key: str, metadata: Optional[dict[str, Any]] = None) -> SendResult:
        """A question card. Its labels lose Hermes's "(Recommended)" mark (``recommended`` says which),
        its question the gateway's typed-skip hint; a question in a series says which of how many. A
        typed message in the chat always answers it (``mark_awaiting_text``)."""
        if self._store is None:
            return SendResult(success=False, error="Aleph is not connected", retryable=True)
        chat = self._outbound_chat(chat_id)
        if chat is None:
            return SendResult(success=False, error="the chat was deleted")
        from tools.clarify_gateway import get_pending, mark_awaiting_text
        from tools.clarify_tool import strip_recommended
        raw = [str(choice) for choice in (choices or [])]
        labels = [strip_recommended(label) for label in raw]
        entry = get_pending(clarify_id)
        multi = bool(getattr(entry, "multi_select", False)) and bool(labels)
        payload: dict[str, Any] = {"chat": chat, "clarify_id": clarify_id, "question": _bare_question(question),
                                   "choices": labels, "multi_select": multi, "created_at": now_iso()}
        recommended = next((i for i, label in enumerate(raw) if label.strip() != labels[i]), None)
        if recommended is not None:
            payload["recommended"] = recommended
        series = (metadata or {}).get("_clarify_series")
        if isinstance(series, dict) and int(series.get("count") or 0) > 1:
            payload["index"], payload["count"] = int(series["index"]), int(series["count"])
        mark_awaiting_text(clarify_id)
        # The entry is kept to read the answer when the clarify ends some other way.
        self._clarifies[clarify_id] = {"chat": chat, "raw": raw, "labels": labels, "multi": multi,
                                       "answered": False, "entry": entry}
        await self._log("clarify.request", payload)
        return SendResult(success=True, message_id=clarify_id)

    async def retire_clarify_card(self, clarify_id: str, notice: str) -> None:
        """The clarify ended without ``clarify.respond``: a typed answer in the chat, a timeout or a
        reset. Logged so the phone's card stops offering buttons."""
        card = self._clarifies.pop(clarify_id, None)
        if card is None or card.get("answered") or self._store is None:
            return
        from tools.clarify_gateway import SKIPPED
        response = getattr(card.get("entry"), "response", None)
        if response == SKIPPED:
            outcome = {"answer": None, "choices": None, "by": "user"}
        elif not isinstance(response, str) or not response or response.startswith("\x00"):
            outcome = {"answer": None, "choices": None, "by": "timeout"}  # CANCELLED is no answer
        else:
            outcome = {**_clarify_answer(card, response), "by": "user"}
        await self._log("clarify.resolved", {"chat": card["chat"], "clarify_id": clarify_id, **outcome})
        if outcome["by"] == "user":
            await self._read_up_to_latest(card["chat"])  # the typed answer reached the agent

    async def _respond_clarify(self, params: dict[str, Any]) -> None:
        """``clarify.respond {clarify_id, choices: [index], message_id}`` or ``{clarify_id, skip: true}``.
        A pick is the person's message: logged under the phone's ``message_id`` (so a resend is the
        same message) with the picked labels as its text, then ``clarify.resolved``. It reaches the
        agent as the question's answer, not as a turn of its own. A typed answer is an ordinary
        ``message.send``."""
        clarify_id = params.get("clarify_id")
        if not isinstance(clarify_id, str):
            raise RpcError(INVALID_PARAMS, "clarify_id is required")
        picks, message_id = params.get("choices"), params.get("message_id")
        skip = params.get("skip") is True and picks is None
        if not skip:
            if not isinstance(message_id, str) or not message_id.strip() or len(message_id) > 128:
                raise RpcError(INVALID_PARAMS, "message_id is required with choices")
            async with self._intake_lock:
                existing = await asyncio.to_thread(self.store.message, message_id)
            if existing is not None:
                if existing.sender != "user":
                    raise RpcError(INVALID_PARAMS, "message_id belongs to another message")
                return  # a resend after a lost answer: the pick was taken the first time
        card = self._clarifies.get(clarify_id)
        if card is None:
            question = self.projects.question(clarify_id)
            if question is None:
                raise RpcError(INVALID_PARAMS, "no pending question with that clarify_id")
            if not skip:
                _check_picks(picks, *question)
            await self.projects.answer_question(clarify_id, None if skip else list(picks), message_id)
            return
        from tools.clarify_gateway import SKIPPED, resolve_gateway_clarify
        chat = card["chat"]
        if skip:
            response, outcome = SKIPPED, {"answer": None, "choices": None}
        else:
            _check_picks(picks, card["labels"], card["multi"])
            # What Hermes's own typed-pick path hands the agent: the label, or for several a JSON list.
            response = (json.dumps([card["raw"][i].strip() for i in picks], ensure_ascii=False) if card["multi"]
                        else card["raw"][picks[0]])
            outcome = {"answer": ", ".join(card["labels"][i] for i in picks), "choices": list(picks)}
        card["answered"] = True
        resolved = resolve_gateway_clarify(clarify_id, response)
        self._clarifies.pop(clarify_id, None)
        if not resolved:
            outcome = {"answer": None, "choices": None}
        elif not skip:
            await self._log_answer({"chat": chat}, message_id, outcome["answer"])
        await self._log("clarify.resolved", {"chat": chat, "clarify_id": clarify_id,
                                             **outcome, "by": "user" if resolved else "timeout"})
        if resolved and not skip:
            await self._read_up_to_latest(chat)

    async def _log_answer(self, scope: dict[str, Any], message_id: str, text: str) -> LoggedEvent:
        """The person's picked answer as their message where it was asked (``scope``: its chat, or its
        project and thread). It is already the question's answer, so it starts no turn."""
        async with self._intake_lock:
            self._dedup.is_duplicate(message_id)
            event = await self._log("message.new", {**scope, "id": message_id, "sender": "user", "text": text,
                                                    "attachments": [], "created_at": now_iso()},
                                    message={"id": message_id, "sender": "user", "kind": "text", "text": text,
                                             "attachments": []})
            chat = scope.get("chat")
            if chat is not None:
                await asyncio.to_thread(self.store.mark_dispatched, message_id)
                self._last_user_message[chat] = message_id
                await asyncio.to_thread(self.store.set_meta, f"last_user_message:{chat}", message_id)
        return event

    async def _settle_stale_cards(self) -> None:
        """Every request in the log ends in its ``resolved``: one this process is not waiting on (it
        restarted, the session ended) is settled now, an approval as ``cancelled``, a question as
        ``timeout``. A project's request is settled where it was asked, in its project and thread."""
        for kind, request in await asyncio.to_thread(self.store.unsettled_cards):
            if request.get("project") is not None:
                scope = {"project": request["project"], "thread": request.get("thread") or request["project"]}
            else:
                scope = {"chat": request.get("chat") or CHAT_ID}
            if kind == "approval.request" and request.get("request_id") not in self._approvals:
                await self._log("approval.resolved", {**scope, "request_id": request.get("request_id"),
                                                      "choice": None, "by": "cancelled"})
            elif kind == "clarify.request" and request.get("clarify_id") not in self._clarifies:
                await self._log("clarify.resolved", {**scope, "clarify_id": request.get("clarify_id"),
                                                     "answer": None, "choices": None, "by": "timeout"})

    # ── files ──────────────────────────────────────────────────────────────────────────────────

    async def _file_ticket(self, params: dict[str, Any]) -> dict[str, Any]:
        """``file.ticket {size}`` before an upload, ``{id}`` for a fresh download link."""
        if self._tickets is None:
            raise RpcError(INVALID_PARAMS, "not connected")
        if "id" in params:
            file_id = params.get("id")
            stored = await asyncio.to_thread(self.store.file, file_id) if isinstance(file_id, str) else None
            if stored is None or not os.path.isfile(stored.path):
                raise RpcError(INVALID_PARAMS, "no such file")
            ticket = self._tickets.issue_download(stored.id)
        else:
            size = params.get("size")
            limit = upload_limit()
            if isinstance(size, bool) or not isinstance(size, int) or size < 16:
                raise RpcError(INVALID_PARAMS, "size must be the ciphertext's byte count (the file's plus 16)")
            if size > limit + 16:
                raise RpcError(INVALID_PARAMS, f"the file is too large: at most {limit // (1024 * 1024)} MB",
                               {"max_bytes": limit})
            ticket = self._tickets.issue_upload(size)
        return {"ticket": ticket, "url": file_url(ticket)}

    def upload_size(self, ticket: str) -> Optional[int]:
        return self._tickets.upload_size(ticket) if self._tickets is not None else None

    async def accept_upload(self, ticket: str, data: bytes) -> bool:
        if self._tickets is None:
            return False
        return await asyncio.to_thread(self._tickets.accept_upload, ticket, data)

    def redeem_download(self, ticket: str) -> Optional[str]:
        """The ciphertext path a download ticket opens (once), or ``None``."""
        if self._tickets is None or self._store is None:
            return None
        file_id = self._tickets.redeem_download(ticket)
        stored = self.store.file(file_id) if file_id else None
        return stored.path if stored is not None and os.path.isfile(stored.path) else None

    def _with_links(self, attachments: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Attachments as a logged ``message.new`` carries them: each with a fresh download link."""
        if self._tickets is None:
            return attachments
        return [{**description, "url": file_url(self._tickets.issue_download(str(description["id"])))}
                for description in attachments]

    async def _take_uploads(self, uploads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """``message.send`` attachments ``{id, ticket, key, name, mime}``: decrypt each upload, hand the
        plaintext to the gateway's media cache (what the agent reads) and keep the ciphertext (what
        downloads serve), filed under the id the phone chose, so the phone finds its own copy by it
        again after refilling from history. All are checked before any is spent. Runs under
        ``_intake_lock``, so two sends cannot claim one id."""
        if self._tickets is None:
            raise RpcError(INVALID_PARAMS, "not connected")
        opened, ids = [], set()
        for upload in uploads:
            file_id = upload.get("id")
            if not isinstance(file_id, str) or not FILE_ID.fullmatch(file_id):
                raise RpcError(INVALID_PARAMS, "an attachment's id must be f_ and 32 lowercase hex digits")
            if file_id in ids or await asyncio.to_thread(self.store.file, file_id) is not None:
                raise RpcError(INVALID_PARAMS, f"the file id {file_id} is already taken")
            ids.add(file_id)
            ticket, key = upload.get("ticket"), upload.get("key")
            name, mime = upload.get("name"), upload.get("mime")
            path = self._tickets.uploaded(ticket) if isinstance(ticket, str) else None
            if path is None:
                raise RpcError(INVALID_PARAMS, "unknown or unfinished upload ticket")
            try:
                plaintext = decrypt_file(from_b64url(key) if isinstance(key, str) else b"",
                                         await asyncio.to_thread(path.read_bytes))
            except (ValueError, OSError) as exc:
                raise RpcError(INVALID_PARAMS, f"the upload does not decrypt with its key: {exc}") from exc
            name = Path(name).name.replace("\x00", "").strip()[:200] if isinstance(name, str) else ""
            mime = (mime.split(";", 1)[0].strip().lower() if isinstance(mime, str) else "") or "application/octet-stream"
            opened.append((file_id, ticket, str(key), name or "file" + (mimetypes.guess_extension(mime) or ""),
                           mime, path, plaintext, _upload_hints(upload)))
        # Into the media cache first, all of them: a file the gateway refuses (too big, not what its
        # type claims) fails the send before any ticket is spent.
        cached_files = []
        for _file_id, _ticket, _key, name, mime, _path, plaintext, _hints in opened:
            try:
                cached = await cache_media_bytes_async(plaintext, filename=name, mime_type=mime)
            except ValueError as exc:
                raise RpcError(INVALID_PARAMS, f"{name} was refused: {exc}") from exc
            if cached is None:
                raise RpcError(INVALID_PARAMS, f"{name} could not be read")
            cached_files.append(cached)
        attachments = []
        for (file_id, ticket, key, name, mime, path, plaintext, hints), cached in zip(opened, cached_files):
            dest = self.store.files_dir / f"{file_id}.bin"
            await asyncio.to_thread(os.replace, path, dest)
            self._tickets.spend_upload(ticket)
            media_type = cached.media_type or mime
            description = self._describe(file_id, name, media_type, _file_kind(cached.kind, media_type, name),
                                         len(plaintext), cached.path, key, hints)
            await asyncio.to_thread(self.store.add_file, description, str(dest), cached.path)
            attachments.append(description)
        return attachments

    @staticmethod
    def _describe(file_id: str, name: str, mime: str, kind: str, size: int, plaintext_path: str,
                  key: str, hints: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        """A file description. An image's size is measured; otherwise what the phone said is kept
        (``width``/``height`` for an image or video, ``duration`` for a video or audio)."""
        hints = hints or {}
        description: dict[str, Any] = {"id": file_id, "name": name, "mime": mime, "kind": kind, "size": size}
        if kind in ("image", "video"):
            dims = _image_size(plaintext_path) if kind == "image" else None
            if dims is not None:
                description["width"], description["height"] = dims
            elif "width" in hints and "height" in hints:
                description["width"], description["height"] = hints["width"], hints["height"]
        if kind in ("video", "audio", "voice") and "duration" in hints:
            description["duration"] = hints["duration"]
        description["key"] = key
        return description

    async def _register_agent_file(self, source_path: str, *, kind: str, name: Optional[str] = None) -> dict[str, Any]:
        """Encrypt a file the agent sends into Aleph's store (the original may be a temp/cache file)."""
        src = Path(source_path).expanduser()
        if not src.is_file():
            raise FileNotFoundError(source_path)
        display = name or src.name
        plaintext = await asyncio.to_thread(src.read_bytes)
        key, ciphertext = encrypt_file(plaintext)
        file_id = f"f_{uuid.uuid4().hex}"
        dest = self.store.files_dir / f"{file_id}.bin"
        await asyncio.to_thread(dest.write_bytes, ciphertext)
        mime = mimetypes.guess_type(display)[0] or mimetypes.guess_type(str(src))[0] or "application/octet-stream"
        description = self._describe(file_id, display, mime, kind, len(plaintext), str(src), b64url(key))
        await asyncio.to_thread(self.store.add_file, description, str(dest), None)
        return description

    async def _send_file(self, chat_id: str, path: str, caption: Optional[str], *, kind: str,
                         name: Optional[str] = None, reply_to: Optional[str] = None) -> SendResult:
        if self._store is None:
            return SendResult(success=False, error="Aleph is not connected", retryable=True)
        try:
            description = await self._register_agent_file(path, kind=kind, name=name)
        except (OSError, ValueError) as exc:
            logger.warning("Aleph: cannot attach %s: %s", path, exc)
            return SendResult(success=False, error=f"cannot read {path}: {exc}")
        return await self._send_message(chat_id, caption or "", [description], reply_to=reply_to)

    async def send_image_file(self, chat_id: str, image_path: str, caption: Optional[str] = None,
                              reply_to: Optional[str] = None, metadata: Optional[dict[str, Any]] = None,
                              **kwargs) -> SendResult:
        return await self._send_file(chat_id, image_path, caption, kind="image", reply_to=reply_to)

    async def send_document(self, chat_id: str, file_path: str, caption: Optional[str] = None,
                            file_name: Optional[str] = None, reply_to: Optional[str] = None,
                            metadata: Optional[dict[str, Any]] = None, **kwargs) -> SendResult:
        return await self._send_file(chat_id, file_path, caption, kind="file", name=file_name, reply_to=reply_to)

    async def send_voice(self, chat_id: str, audio_path: str, caption: Optional[str] = None,
                         reply_to: Optional[str] = None, metadata: Optional[dict[str, Any]] = None,
                         **kwargs) -> SendResult:
        return await self._send_file(chat_id, audio_path, caption, kind="voice", reply_to=reply_to)

    async def send_video(self, chat_id: str, video_path: str, caption: Optional[str] = None,
                         reply_to: Optional[str] = None, metadata: Optional[dict[str, Any]] = None,
                         **kwargs) -> SendResult:
        return await self._send_file(chat_id, video_path, caption, kind="video", reply_to=reply_to)

    async def send_files(self, chat_id: str, file_paths: list[str], caption: str = "") -> SendResult:
        """Several files on one message (send_message with media)."""
        if self._store is None:
            return SendResult(success=False, error="Aleph is not connected", retryable=True)
        attachments = []
        for path in file_paths:
            mime = mimetypes.guess_type(path)[0] or ""
            kind = ("image" if mime.startswith("image/") else "video" if mime.startswith("video/")
                    else "audio" if mime.startswith("audio/") else "file")
            try:
                attachments.append(await self._register_agent_file(path, kind=kind))
            except (OSError, ValueError) as exc:
                logger.warning("Aleph: cannot attach %s: %s", path, exc)
        if not attachments and not caption.strip():
            return SendResult(success=False, error="no readable files")
        return await self._send_message(chat_id, caption, attachments)

    # ── misc ───────────────────────────────────────────────────────────────────────────────────

    async def get_chat_info(self, chat_id: str) -> dict[str, Any]:
        chat = str(chat_id or CHAT_ID)
        side = self._chats.get(chat)
        return {"name": (side.title or "Side chat") if side is not None else CHAT_NAME, "type": "dm", "chat_id": chat}

    def format_message(self, content: str) -> str:
        return content  # Markdown goes through untouched; Aleph renders it

