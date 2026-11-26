"""The agent's profile on Aleph: its name and avatar (protocol "Agent profile").

Only the agent changes them, with the ``aleph`` tools (``tools.py``); the server keeps them and is
the one truth for every device. This module holds what does not need the running adapter: name
validation, reading a source (an absolute local path or an ``https`` URL) and turning it into the
stored form: the avatar, a square JPEG of at most 512 pixels a side, and each animated clip, a
square 512-pixel H.264 loop.
"""

from __future__ import annotations

import asyncio
import functools
import hashlib
import io
import os
import re
import shutil
import subprocess
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path

DEFAULT_NAME = "Aleph"
MAX_NAME_CHARS = 32
AVATAR_SIDE = 512
MAX_AVATAR_SOURCE_BYTES = 20 * 1024 * 1024
MAX_CLIP_SOURCE_BYTES = 50 * 1024 * 1024
CLIP_NAMES = ("idle", "working")
CLIP_SECONDS = 4
MAX_CLIP_FPS = 30
MAX_CLIP_BYTES = 2 * 1024 * 1024
# Mean difference (0-255) of the first and last frames, shrunk to 16x16 grey, under which a clip
# already ends where it starts.
LOOP_TOLERANCE = 4
FFMPEG_TIMEOUT_SECONDS = 120
# The first release that decodes animated WebP; the fps expression below needs a recent one too.
MIN_FFMPEG_MAJOR = 8
FETCH_TIMEOUT_SECONDS = 20.0
MAX_REDIRECTS = 5
# Decompression bombs: a source this many pixels or more is refused before it is decoded.
MAX_SOURCE_PIXELS = 64_000_000
SUPPORTED_FORMATS = {"PNG", "JPEG", "MPO", "HEIF", "WEBP", "GIF"}
JPEG_QUALITY = 90


class ProfileError(ValueError):
    """What the agent did wrong, said so it can fix it (the tool's ``isError`` text)."""


@dataclass(frozen=True)
class Avatar:
    jpeg: bytes
    width: int
    height: int

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.jpeg).hexdigest()


@dataclass(frozen=True)
class Clip:
    mp4: bytes

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.mp4).hexdigest()


def clean_name(raw: object) -> str:
    """A valid display name, or ``ProfileError``: 1 to 32 characters after trimming, no line breaks
    or other control characters. Characters are Unicode code points."""
    if not isinstance(raw, str):
        raise ProfileError("name must be a string.")
    name = raw.strip()
    if not name:
        raise ProfileError("name is empty. Give 1 to 32 characters.")
    if any(unicodedata.category(ch) in ("Cc", "Zl", "Zp") for ch in name):
        raise ProfileError("name must be one line: no line breaks or control characters.")
    if len(name) > MAX_NAME_CHARS:
        raise ProfileError(f"name is {len(name)} characters; the limit is {MAX_NAME_CHARS}. Choose a shorter one.")
    return name


# ── reading a source ───────────────────────────────────────────────────────────────────────────


def read_local(path_text: str, *, what: str = "avatar", limit: int = MAX_AVATAR_SOURCE_BYTES) -> bytes:
    path = Path(os.path.expanduser(path_text))
    if not path.is_absolute():
        raise ProfileError(f"{what} path {path_text!r} is not absolute. Pass an absolute path, such as the one an "
                           "image or video tool returned, or an https URL.")
    if not path.exists():
        raise ProfileError(f"{what} file {path} does not exist.")
    if not path.is_file():
        raise ProfileError(f"{what} path {path} is not a file.")
    size = path.stat().st_size
    if size > limit:
        raise ProfileError(f"{what} file is {size // (1024 * 1024)} MB; the limit is {_megabytes(limit)}.")
    return path.read_bytes()


def _megabytes(limit: int) -> str:
    return f"{limit // (1024 * 1024)} MB"


def _check_https(url: str, what: str) -> None:
    from urllib.parse import urlsplit
    if urlsplit(url).scheme.lower() != "https":
        raise ProfileError(f"{what} URL must use https: {url}")
    from tools.url_safety import is_safe_url
    if not is_safe_url(url):
        raise ProfileError(f"{what} URL points at a private or blocked address: {url}")


async def fetch_https(url: str, *, what: str = "avatar", limit: int = MAX_AVATAR_SOURCE_BYTES,
                      client_factory=None) -> bytes:
    """GET an https URL (every redirect https too, and not to a private address), at most ``limit``."""
    import httpx
    await asyncio.to_thread(_check_https, url, what)
    factory = client_factory or (lambda: httpx.AsyncClient(timeout=FETCH_TIMEOUT_SECONDS, follow_redirects=False))
    async with factory() as client:
        for _ in range(MAX_REDIRECTS + 1):
            try:
                async with client.stream("GET", url) as response:
                    if response.status_code in (301, 302, 303, 307, 308):
                        location = response.headers.get("location")
                        if not location:
                            raise ProfileError(f"{what} URL redirected without a location: {url}")
                        url = str(response.url.join(location))
                        await asyncio.to_thread(_check_https, url, what)
                        continue
                    if response.status_code != 200:
                        raise ProfileError(f"fetching the {what} failed: HTTP {response.status_code} from {url}")
                    declared = response.headers.get("content-length")
                    too_big = f"the {what} at that URL is over the {_megabytes(limit)} limit."
                    if declared and declared.isdigit() and int(declared) > limit:
                        raise ProfileError(too_big)
                    data = bytearray()
                    async for chunk in response.aiter_bytes():
                        data += chunk
                        if len(data) > limit:
                            raise ProfileError(too_big)
                    return bytes(data)
            except httpx.HTTPError as exc:
                raise ProfileError(f"fetching the {what} failed: {exc.__class__.__name__}: {exc}") from exc
    raise ProfileError(f"{what} URL redirected more than {MAX_REDIRECTS} times: {url}")


async def read_source(source: object, *, what: str = "avatar", limit: int = MAX_AVATAR_SOURCE_BYTES,
                      **fetch_kwargs) -> bytes:
    if not isinstance(source, str) or not source.strip():
        raise ProfileError(f"{what} must be an absolute file path or an https URL.")
    source = source.strip()
    if "://" in source:
        return await fetch_https(source, what=what, limit=limit, **fetch_kwargs)
    return await asyncio.to_thread(read_local, source, what=what, limit=limit)


# ── normalizing ────────────────────────────────────────────────────────────────────────────────


def normalize(data: bytes) -> Avatar:
    """Upright, center-cropped square, at most 512 pixels, flattened onto white, as a JPEG without
    metadata. ``ProfileError`` if it is not a PNG, JPEG, HEIC, WebP or GIF image or a video, whose
    first frame is taken."""
    from PIL import Image, ImageOps, UnidentifiedImageError
    try:
        import pillow_heif  # HEIC (iPhone photos); a core dependency, but stay usable without it
        pillow_heif.register_heif_opener()
    except Exception:
        pass
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in SUPPORTED_FORMATS:
                raise ProfileError(f"the avatar is a {image.format} file; use a PNG, JPEG, HEIC, WebP or GIF image.")
            if image.width * image.height >= MAX_SOURCE_PIXELS:
                raise ProfileError(f"the avatar is {image.width}x{image.height} pixels; use a smaller image.")
            image.seek(0)  # a GIF's (or WebP's) first frame
            image.load()
            upright = ImageOps.exif_transpose(image)
    except ProfileError:
        raise
    except UnidentifiedImageError as exc:
        frame = _first_frame(data)
        if frame is None:
            raise ProfileError("the avatar is not a readable image or video. Use a PNG, JPEG, HEIC, WebP or GIF "
                               "image, or a video.") from exc
        return normalize(frame)
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise ProfileError(f"the avatar is not a readable image ({exc.__class__.__name__}). Use a PNG, JPEG, HEIC, "
                           "WebP or GIF file.") from exc
    rgba = upright.convert("RGBA")
    flat = Image.new("RGB", rgba.size, (255, 255, 255))
    flat.paste(rgba, mask=rgba.getchannel("A"))
    side = min(flat.size)
    left, top = (flat.width - side) // 2, (flat.height - side) // 2
    square = flat.crop((left, top, left + side, top + side))
    if side > AVATAR_SIDE:
        square = square.resize((AVATAR_SIDE, AVATAR_SIDE), Image.Resampling.LANCZOS)
    out = io.BytesIO()
    square.save(out, format="JPEG", quality=JPEG_QUALITY, optimize=True, progressive=True)
    return Avatar(out.getvalue(), square.width, square.height)


async def load_avatar(source: object, **fetch_kwargs) -> Avatar:
    data = await read_source(source, **fetch_kwargs)
    return await asyncio.to_thread(normalize, data)


# ── clips ──────────────────────────────────────────────────────────────────────────────────────

# Centered square, 512 pixels, at most 30 frames a second, in the pixel format every phone decodes.
_SQUARE = (f"fps='min(source_fps,{MAX_CLIP_FPS})',crop='min(iw,ih)':'min(iw,ih)',"
           f"scale={AVATAR_SIDE}:{AVATAR_SIDE}:flags=lanczos,setsar=1")
# Forward, then backward without either end's frame repeated, so the loop never holds a frame.
_BOUNCE = ("split[forward][back];[back]trim=start_frame=1,setpts=PTS-STARTPTS,reverse,"
           "trim=start_frame=1,setpts=PTS-STARTPTS[reversed];[forward][reversed]concat=n=2:v=1:a=0")


def _ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if path is None:
        raise ProfileError("ffmpeg is not installed on this machine, so clips cannot be made. Ask the person to "
                           "install ffmpeg.")
    major = _major_version(path)
    if major is not None and major < MIN_FFMPEG_MAJOR:
        raise ProfileError(f"ffmpeg on this machine is too old (version {major}; clips need {MIN_FFMPEG_MAJOR} "
                           "or newer). Ask the person to update it.")
    return path


@functools.cache
def _major_version(path: str) -> int | None:
    """ffmpeg's major version, or None for a build that names no release (one from git)."""
    done = subprocess.run([path, "-version"], capture_output=True, timeout=10, check=False)
    found = re.match(r"ffmpeg version n?(\d+)\.", done.stdout.decode(errors="replace"))
    return int(found[1]) if found else None


def _run(arguments: list[str]) -> subprocess.CompletedProcess:
    try:
        return subprocess.run([_ffmpeg(), "-nostdin", "-v", "error", *arguments], capture_output=True,
                              timeout=FFMPEG_TIMEOUT_SECONDS, check=False)
    except subprocess.TimeoutExpired as exc:
        raise ProfileError(f"the clip took over {FFMPEG_TIMEOUT_SECONDS} seconds to convert. Use a smaller or "
                           "shorter source.") from exc


def _first_frame(data: bytes) -> bytes | None:
    """A video's first frame as a PNG, or None when ffmpeg cannot read it (or is missing)."""
    with tempfile.TemporaryDirectory() as work:
        source = Path(work) / "source"
        source.write_bytes(data)
        try:
            done = _run(["-i", str(source), "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "-"])
        except ProfileError:
            return None
    return done.stdout if done.returncode == 0 and done.stdout else None


def normalize_clip(data: bytes) -> Clip:
    """The stored form of an animated clip: its first 4 seconds, a centered 512-pixel square, at most
    30 fps, silent, H.264 High yuv420p with the index first, at most 2 MB. A clip that already ends
    where it starts loses its last frame, the start's repeat; any other plays forward, then backward."""
    with tempfile.TemporaryDirectory() as work:
        source, out = Path(work) / "source", Path(work) / "clip.mp4"
        source.write_bytes(data)
        trimmed = ["-t", str(CLIP_SECONDS), "-i", str(source)]
        thumbs = _run([*trimmed, "-an", "-vf", f"{_SQUARE},scale=16:16,format=gray", "-f", "rawvideo", "-"])
        frames = [thumbs.stdout[i:i + 256] for i in range(0, len(thumbs.stdout) - 255, 256)]
        if thumbs.returncode != 0 or not frames:
            raise ProfileError("the clip is not a readable video. Use a GIF, animated WebP, MP4, MOV or WebM file.")
        if len(frames) < 2:
            raise ProfileError("the clip is a still image. Use a GIF, animated WebP, MP4, MOV or WebM with motion.")
        loops = sum(abs(a - b) for a, b in zip(frames[0], frames[-1])) / 256 <= LOOP_TOLERANCE
        seconds = CLIP_SECONDS * (1 if loops else 2)
        # A rate cap whose worst case (a full second of buffer on top) still fits the size limit.
        rate = MAX_CLIP_BYTES * 8 * 9 // 10 // (seconds + 1)
        ending = f",trim=end_frame={len(frames) - 1}" if loops else f",{_BOUNCE}"
        graph = f"[0:v]{_SQUARE},format=yuv420p{ending}[clip]"
        encoded = _run([*trimmed, "-filter_complex", graph, "-map", "[clip]", "-an", "-c:v", "libx264",
                        "-profile:v", "high", "-pix_fmt", "yuv420p", "-crf", "23", "-maxrate", str(rate),
                        "-bufsize", str(rate), "-movflags", "+faststart", "-map_metadata", "-1", str(out)])
        if encoded.returncode != 0:
            detail = encoded.stderr.decode(errors="replace").strip().splitlines()[-1:] or ["no detail"]
            raise ProfileError(f"the clip could not be converted: {detail[0]}")
        mp4 = out.read_bytes()
    if len(mp4) > MAX_CLIP_BYTES:
        raise ProfileError("the clip is still over 2 MB after conversion. Use a simpler or shorter clip.")
    return Clip(mp4)


async def load_clip(source: object, **fetch_kwargs) -> Clip:
    data = await read_source(source, what="clip", limit=MAX_CLIP_SOURCE_BYTES, **fetch_kwargs)
    return await asyncio.to_thread(normalize_clip, data)
