"""The ``aleph`` toolset: tools the agent calls to act on the Aleph app (protocol "Tools").

Each tool is defined the way MCP defines one (revision 2025-06-18: ``name``, ``title``,
``description``, ``inputSchema``, ``outputSchema``, ``annotations``) and answers with a
``CallToolResult``: one text block the agent can relay plus ``structuredContent`` matching
``outputSchema``, or ``isError: true`` with a text block that says what to fix. Inside Hermes they
are plugin tools: the input schema is the tool's parameters and the result is the
``CallToolResult`` as JSON.

They act on the running gateway's Aleph adapter, so they are offered only in a process where that
adapter is connected (``check_fn``), and run on the gateway's loop.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Optional

from plugins.platforms.aleph.profile import (CLIP_NAMES, MAX_NAME_CHARS, ProfileError, clean_name, load_avatar,
                                             load_clip)

logger = logging.getLogger(__name__)

TOOLSET = "aleph"

_AVATAR_INFO = {
    "type": ["object", "null"],
    "description": "The avatar as stored, or null for the app's drawn default.",
    "properties": {
        "width": {"type": "integer", "description": "Pixels."},
        "height": {"type": "integer", "description": "Pixels."},
        "updated_at": {"type": "string", "description": "When it was set, ISO 8601."},
        "path": {"type": "string", "description": "A copy of the still on this machine, as a JPEG."},
    },
    "required": ["width", "height", "updated_at", "path"],
    "additionalProperties": False,
}
_CLIPS_INFO = {"type": "array", "items": {"type": "string", "enum": list(CLIP_NAMES)},
               "description": "The names of the animated clips that are set."}
_VIDEO_GENERATION = {"type": "string", "enum": ["available", "not_configured"],
                     "description": "Whether video_generate can run on this machine."}

GET_PROFILE = {
    "name": "aleph_get_profile",
    "title": "Get your Aleph profile",
    "description": (
        "Read your own name and avatar as the person sees them in the Aleph app. avatar is null when you "
        "have none and the app draws its default mark; its path is a copy of the still you can read or pass "
        "to other tools. avatar_clips lists the animated clips you have set. "
        "video_generation says whether the video_generate tool can run on this machine: \"available\", or "
        "\"not_configured\" when no video provider is selected in Hermes (the person can select one in "
        "Hermes's tools setup)."),
    "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    "outputSchema": {
        "type": "object",
        "properties": {"name": {"type": "string"}, "avatar": _AVATAR_INFO, "avatar_clips": _CLIPS_INFO,
                       "video_generation": _VIDEO_GENERATION},
        "required": ["name", "avatar", "avatar_clips", "video_generation"],
        "additionalProperties": False,
    },
    "annotations": {"readOnlyHint": True, "openWorldHint": False},
}

SET_PROFILE = {
    "name": "aleph_set_profile",
    "title": "Change your Aleph name or avatar",
    "description": (
        "Change your own name, avatar, or both in the Aleph app. Only you can change them: the app has no "
        "editor. Every device shows the change at once.\n"
        f"- name: 1 to {MAX_NAME_CHARS} characters, one line.\n"
        "- avatar: the still picture. An absolute file path on this machine or an https URL, to a PNG, "
        "JPEG, HEIC, WebP, GIF or video (first frame) of at most 20 MB. It is turned upright, cropped to "
        "its centered square and scaled down to 512 pixels. A new avatar removes all clips.\n"
        "- avatar_clips: short silent loops of your avatar that the app plays in place of the still. idle "
        "plays on your page in the app; working plays at the top of the chat while you are working on a "
        "reply. Either may be missing: the app then shows the still. Each value is an absolute path or "
        "https URL to a GIF, animated WebP, MP4, MOV or WebM of at most 50 MB, or null to remove that clip. "
        "A clip is cropped to its centered square, scaled to 512 pixels, cut to its first 4 seconds and "
        "made silent; unless it already ends where it starts, it is played forward then backward so it "
        "loops. A clip can come from a file the person sent, or from video_generate with your avatar as "
        "the starting image when video_generation is \"available\" (see aleph_get_profile). Clips need an "
        "avatar: set one first or in the same call.\n"
        "- reset_avatar: true goes back to the app's default mark and removes all clips. Not together with "
        "avatar or avatar_clips.\n"
        "Give at least one. On an error (isError true) nothing was changed."),
    "inputSchema": {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": f"Your new name, 1 to {MAX_NAME_CHARS} characters, one line."},
            "avatar": {"type": "string",
                       "description": "Absolute path or https URL of the new avatar image."},
            "avatar_clips": {
                "type": "object",
                "description": "Clips by name: an absolute path or https URL each, or null to remove it.",
                "properties": {name: {"type": ["string", "null"]} for name in CLIP_NAMES},
                "additionalProperties": False,
            },
            "reset_avatar": {"type": "boolean", "description": "true to go back to the default avatar."},
        },
        "additionalProperties": False,
    },
    "outputSchema": {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "avatar": _AVATAR_INFO,
            "avatar_clips": _CLIPS_INFO,
            "video_generation": _VIDEO_GENERATION,
            "changed": {"type": "array", "items": {"type": "string", "enum": ["name", "avatar", "avatar_clips"]},
                        "description": "What actually changed; empty when everything was already so."},
        },
        "required": ["name", "avatar", "avatar_clips", "video_generation", "changed"],
        "additionalProperties": False,
    },
    "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
}

REACT = {
    "name": "aleph_react",
    "title": "React to a message in Aleph",
    "description": (
        "React to one of the person's messages in Aleph with a single emoji, the way they would tap back "
        "in Messages. It goes on the person's latest message unless you say otherwise; messages_back "
        "reaches an earlier one (1 = the one before the latest), message_id a specific one. One reaction "
        "per message: another emoji replaces yours, an empty string takes it back."),
    "inputSchema": {
        "type": "object",
        "properties": {
            "emoji": {"type": "string",
                      "description": "One emoji (e.g. '❤️', '😂', '👍'), or an empty string to take your reaction back."},
            "messages_back": {"type": "integer", "minimum": 0,
                              "description": "Optional. 0 (the default) is the person's latest message, 1 the one before, and so on."},
            "message_id": {"type": "string",
                           "description": "Optional. A specific message's id, instead of messages_back."},
        },
        "required": ["emoji"],
        "additionalProperties": False,
    },
    "outputSchema": {
        "type": "object",
        "properties": {
            "message_id": {"type": "string", "description": "The message reacted to."},
            "emoji": {"type": ["string", "null"], "description": "Your reaction on it now; null when taken back."},
        },
        "required": ["message_id", "emoji"],
        "additionalProperties": False,
    },
    "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
}

MAX_OPTION_CHARS = 40

OPTIONS = {
    "name": "aleph_options",
    "title": "Offer reply choices in Aleph",
    "description": (
        "Offer the person 2 to 4 replies they can send with one tap, under the message you are about to "
        f"write in Aleph: each one line of at most {MAX_OPTION_CHARS} characters, and a tap sends its text as "
        "the person's message. They ride on your next message this turn; calling it again replaces them. "
        "It is not a question you wait on: the person can always type something else."),
    "inputSchema": {
        "type": "object",
        "properties": {
            "options": {"type": "array", "minItems": 2, "maxItems": 4,
                        "items": {"type": "string", "minLength": 1, "maxLength": MAX_OPTION_CHARS},
                        "description": "2 to 4 short replies, each one line of at most 40 characters, all different."},
        },
        "required": ["options"],
        "additionalProperties": False,
    },
    "outputSchema": {
        "type": "object",
        "properties": {
            "options": {"type": "array", "items": {"type": "string"}, "description": "The options as they will be shown."},
        },
        "required": ["options"],
        "additionalProperties": False,
    },
    "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
}

TOOLS = (GET_PROFILE, SET_PROFILE, REACT, OPTIONS)


def hermes_schema(tool: dict[str, Any]) -> dict[str, Any]:
    """The tool as Hermes registers it: the MCP input schema becomes the parameters."""
    return {"name": tool["name"], "description": tool["description"], "parameters": tool["inputSchema"]}


def ok(text: str, structured: dict[str, Any]) -> str:
    return json.dumps({"content": [{"type": "text", "text": text}], "structuredContent": structured},
                      ensure_ascii=False)


def error(text: str) -> str:
    return json.dumps({"content": [{"type": "text", "text": text}], "isError": True}, ensure_ascii=False)


# ── the live adapter ───────────────────────────────────────────────────────────────────────────


def _live() -> tuple[Any, Any]:
    from gateway.config import Platform
    from tools.send_message_senders import _live_adapter
    runner, adapter = _live_adapter(Platform("aleph"))
    if adapter is None or getattr(adapter, "_store", None) is None:
        return runner, None
    return runner, adapter


def _session_chat() -> str:
    """The Aleph chat this turn is in (a side chat, or ``main`` for any other origin)."""
    from gateway.session_context import get_session_env
    if get_session_env("HERMES_SESSION_PLATFORM", "") == "aleph":
        return get_session_env("HERMES_SESSION_CHAT_ID", "") or "main"
    return "main"


def aleph_connected() -> bool:
    """``check_fn``: the tools work only where the gateway runs a connected Aleph adapter."""
    try:
        return _live()[1] is not None
    except Exception:
        return False


async def _on_gateway(runner: Any, make_coro) -> Any:
    from tools.send_message_tool import _dispatch_on_gateway_loop
    return await _dispatch_on_gateway_loop(runner, make_coro, "aleph tool: failed to schedule on the gateway loop")


def _not_running() -> str:
    return error("The Aleph channel is not running in this process, so the profile cannot be read or changed "
                 "here. It works in conversations that go through the gateway with Aleph enabled.")


# ── handlers ───────────────────────────────────────────────────────────────────────────────────


def _describe(profile: dict[str, Any]) -> str:
    avatar = profile["avatar"]
    picture = (f"an avatar ({avatar['width']}x{avatar['height']}, set {avatar['updated_at']})" if avatar
               else "no avatar (the app shows its default mark)")
    clips = profile["avatar_clips"]
    animated = f"clips: {', '.join(clips)}" if clips else "no clips"
    return (f"Your name in Aleph is {profile['name']!r}, with {picture} and {animated}. "
            f"video_generate is {profile['video_generation'].replace('_', ' ')} here.")


def video_generation() -> str:
    """"available" when a video_generate call would run in an Aleph session: the video_gen toolset is
    enabled for Aleph, and a provider is selected (or is the only one set up) and reports itself
    available. Plugins are discovered once per process, not on every call."""
    from agent import video_gen_registry
    from agent.provider_registry import is_available_safe
    from hermes_cli.config import load_config_readonly
    from hermes_cli.plugins import _ensure_plugins_discovered
    from hermes_cli.tools_config import _get_platform_tools
    if "video_gen" not in _get_platform_tools(load_config_readonly(), "aleph"):
        return "not_configured"
    _ensure_plugins_discovered()
    provider = video_gen_registry.get_active_provider()
    available = provider is not None and is_available_safe(provider, logger, "video_gen provider %s: %s")
    return "available" if available else "not_configured"


async def get_profile(args: dict[str, Any], **_: Any) -> str:
    runner, adapter = _live()
    if adapter is None:
        return _not_running()

    async def read():
        return adapter.profile_view()
    profile = {**await _on_gateway(runner, read), "video_generation": await asyncio.to_thread(video_generation)}
    return ok(_describe(profile), profile)


def _clip_sources(raw: object) -> dict[str, Optional[str]]:
    if not isinstance(raw, dict):
        raise ProfileError("avatar_clips must be an object of clip name to a path, an https URL or null.")
    unknown = sorted(set(raw) - set(CLIP_NAMES))
    if unknown:
        raise ProfileError(f"Unknown clip(s): {', '.join(unknown)}. The clips are {' and '.join(CLIP_NAMES)}.")
    return raw


async def _load_clips(sources: dict[str, Optional[str]]) -> dict[str, Any]:
    async def one(name: str, source: Optional[str]):
        if source is None:
            return None
        try:
            return await load_clip(source)
        except ProfileError as exc:
            raise ProfileError(f"{name}: {exc}") from exc
    loaded = await asyncio.gather(*(one(name, source) for name, source in sources.items()))
    return dict(zip(sources, loaded))


async def set_profile(args: dict[str, Any], **_: Any) -> str:
    args = args or {}
    unknown = sorted(set(args) - {"name", "avatar", "avatar_clips", "reset_avatar"})
    if unknown:
        return error(f"Unknown argument(s): {', '.join(unknown)}. Use name, avatar, avatar_clips or reset_avatar.")
    name_arg, avatar_arg, reset = args.get("name"), args.get("avatar"), args.get("reset_avatar")
    if reset is not None and not isinstance(reset, bool):
        return error("reset_avatar must be true or false.")
    try:
        clip_sources = _clip_sources(args["avatar_clips"]) if "avatar_clips" in args else {}
    except ProfileError as exc:
        return error(f"{exc} Nothing was changed.")
    if name_arg is None and avatar_arg is None and not clip_sources and not reset:
        return error("Nothing to change: give name, avatar, avatar_clips, or reset_avatar: true.")
    if reset and (avatar_arg is not None or clip_sources):
        return error("reset_avatar goes alone: not with avatar or avatar_clips.")
    runner, adapter = _live()
    if adapter is None:
        return _not_running()

    async def read():
        return adapter.profile_view()
    # Before any conversion: a clip takes up to minutes, and without an avatar it would be refused.
    if any(clip_sources.values()) and avatar_arg is None and (await _on_gateway(runner, read))["avatar"] is None:
        return error("Clips need an avatar: set one first or in the same call. Nothing was changed.")
    try:
        name: Optional[str] = clean_name(name_arg) if name_arg is not None else None
        avatar = await load_avatar(avatar_arg) if avatar_arg is not None else None
        clips = await _load_clips(clip_sources)
    except ProfileError as exc:
        return error(f"{exc} Nothing was changed.")

    async def apply():
        return await adapter.update_profile(name=name, avatar=avatar, reset_avatar=bool(reset), clips=clips)
    try:
        result = await _on_gateway(runner, apply)
    except ProfileError as exc:
        return error(f"{exc} Nothing was changed.")
    except Exception as exc:
        logger.warning("Aleph: applying a profile change failed", exc_info=True)
        return error(f"The change could not be applied ({exc.__class__.__name__}: {exc}). Nothing was changed.")
    if isinstance(result, dict) and "error" in result and "changed" not in result:
        return error(f"The change could not be applied: {result['error']}. Nothing was changed.")
    result = {**result, "video_generation": await asyncio.to_thread(video_generation)}
    changed = result["changed"]
    if not changed:
        text = "Nothing changed: that is already your profile. " + _describe(result)
    else:
        what = " and ".join(c.replace("avatar_clips", "clips") for c in changed)
        text = f"Changed your {what}; the person sees it now. " + _describe(result)
    return ok(text, result)


async def react(args: dict[str, Any], **_: Any) -> str:
    from plugins.platforms.aleph.reactions import clean_emoji
    args = args or {}
    unknown = sorted(set(args) - {"emoji", "messages_back", "message_id"})
    if unknown:
        return error(f"Unknown argument(s): {', '.join(unknown)}. Use emoji, and messages_back or message_id.")
    if "emoji" not in args:
        return error("emoji is required: one emoji, or an empty string to take your reaction back.")
    try:
        emoji = clean_emoji(args.get("emoji"))
    except ValueError as exc:
        return error(f"{exc}. Give exactly one emoji, such as ❤️ or 👍.")
    back, message_id = args.get("messages_back"), args.get("message_id")
    if back is not None and (isinstance(back, bool) or not isinstance(back, int) or back < 0):
        return error("messages_back must be 0 or more.")
    if message_id is not None and (not isinstance(message_id, str) or not message_id):
        return error("message_id must be a message id.")
    if message_id and back:
        return error("Give either message_id or messages_back, not both.")
    runner, adapter = _live()
    if adapter is None:
        return _not_running()
    chat = _session_chat()

    async def apply():
        return await adapter.react(emoji, chat=chat, message_id=message_id, messages_back=back or 0)
    try:
        result = await _on_gateway(runner, apply)
    except ValueError as exc:
        return error(f"Could not react: {exc}.")
    except Exception as exc:
        logger.warning("Aleph: reacting failed", exc_info=True)
        return error(f"Could not react ({exc.__class__.__name__}: {exc}).")
    if isinstance(result, dict) and "error" in result and "message_id" not in result:
        return error(f"Could not react: {result['error']}.")
    text = "Reaction removed." if result["emoji"] is None else f"Reacted {result['emoji']}."
    return ok(text, result)


def clean_options(raw: Any) -> list[str]:
    """2 to 4 options, each one trimmed line of 1 to 40 characters, no two the same; ValueError says
    what is wrong."""
    if not isinstance(raw, list) or not 2 <= len(raw) <= 4:
        raise ValueError("give 2 to 4 options")
    options = []
    for item in raw:
        if not isinstance(item, str) or not (option := item.strip()):
            raise ValueError("an option is empty")
        if "\n" in option or "\r" in option:
            raise ValueError(f"{option!r} is more than one line")
        if len(option) > MAX_OPTION_CHARS:
            raise ValueError(f"{option!r} is longer than {MAX_OPTION_CHARS} characters")
        if option in options:
            raise ValueError(f"{option!r} is there twice")
        options.append(option)
    return options


async def offer_options(args: dict[str, Any], **_: Any) -> str:
    try:
        options = clean_options(args.get("options"))
    except ValueError as exc:
        return error(f"Nothing was attached: {exc}. Give 2 to 4 different one-line options of at most "
                     f"{MAX_OPTION_CHARS} characters.")
    runner, adapter = _live()
    if adapter is None:
        return _not_running()
    chat = _session_chat()

    async def apply():
        adapter.set_options(chat, options)
    try:
        await _on_gateway(runner, apply)
    except Exception as exc:
        logger.warning("Aleph: attaching options failed", exc_info=True)
        return error(f"Could not attach the options ({exc.__class__.__name__}: {exc}).")
    return ok("They will show under your next message; don't repeat them in its text.", {"options": options})


def register_tools(ctx) -> None:
    handlers = {"aleph_get_profile": get_profile, "aleph_set_profile": set_profile, "aleph_react": react,
                "aleph_options": offer_options}
    for tool in TOOLS:
        ctx.register_tool(name=tool["name"], toolset=TOOLSET, schema=hermes_schema(tool),
                          handler=handlers[tool["name"]], check_fn=aleph_connected, is_async=True,
                          description=tool["title"], emoji="ℵ")
