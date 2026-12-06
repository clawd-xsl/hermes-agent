"""The avatar's animated clips on Aleph (plugins/platforms/aleph/profile.py, adapter.py, tools.py):
what ffmpeg makes of a clip, clips riding on the still in hello and agent.profile, and whether
video_generate can run."""

from __future__ import annotations

import io
import re
import shutil
import subprocess

import pytest

from plugins.platforms.aleph import profile
from plugins.platforms.aleph import tools as aleph_tools
from plugins.platforms.aleph.profile import Clip, ProfileError, normalize, normalize_clip
from tests.gateway.aleph_phone import connect
from tests.gateway.test_aleph_profile import _get, _image, _set, adapter  # noqa: F401  (the fixture)

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


def _ffmpeg(*arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", *arguments], capture_output=True, check=False)


def _video(tmp_path, name, source, *, seconds=6, extra=()):
    path = tmp_path / name
    done = _ffmpeg("-v", "error", "-f", "lavfi", "-i", f"{source}:d={seconds}", *extra, str(path))
    assert done.returncode == 0, done.stderr
    return path


def _moving(tmp_path, name="moving.mp4"):
    """640x360 at 60 fps with a sine tone: it ends somewhere else than it starts."""
    return _video(tmp_path, name, "testsrc2=s=640x360:r=60", extra=(
        "-f", "lavfi", "-i", "sine=d=6", "-shortest", "-c:v", "libx264", "-c:a", "aac"))


def _probe(mp4: bytes, tmp_path) -> dict:
    path = tmp_path / "probe.mp4"
    path.write_bytes(mp4)
    text = _ffmpeg("-i", str(path)).stderr.decode()
    video = re.search(r"Video: (\w+) \((\w+)\).*?, (\w+)\(.*?(\d+)x(\d+).*?, ([\d.]+) fps", text)
    frames = re.findall(r"frame=\s*(\d+)", _ffmpeg("-i", str(path), "-map", "0:v", "-c", "copy", "-f", "null",
                                                   "-").stderr.decode())
    return {"codec": video[1], "profile": video[2], "pixels": video[3], "size": (int(video[4]), int(video[5])),
            "fps": float(video[6]), "frames": int(frames[-1]), "audio": "Audio:" in text,
            "index_first": mp4.find(b"moov") < mp4.find(b"mdat")}


# ── what a clip becomes ──────────────────────────────────────────────────────────────────────


@needs_ffmpeg
def test_a_clip_becomes_a_silent_square_h264_loop_of_its_first_four_seconds(tmp_path):
    out = normalize_clip(_moving(tmp_path).read_bytes())
    info = _probe(out.mp4, tmp_path)
    assert {k: info[k] for k in ("codec", "profile", "pixels", "size", "fps", "audio", "index_first")} == {
        "codec": "h264", "profile": "High", "pixels": "yuv420p", "size": (512, 512), "fps": 30, "audio": False,
        "index_first": True}
    assert len(out.mp4) <= profile.MAX_CLIP_BYTES
    # Four seconds forward (120 frames), then back without repeating either end (118), so it loops.
    assert info["frames"] == 238


@needs_ffmpeg
def test_a_clip_that_already_loops_drops_the_repeat_of_its_start(tmp_path):
    looped = _video(tmp_path, "loop.mp4", "color=c=teal:s=400x400:r=24", seconds=3, extra=("-c:v", "libx264"))
    info = _probe(normalize_clip(looped.read_bytes()).mp4, tmp_path)
    assert (info["frames"], info["fps"], info["size"]) == (71, 24, (512, 512))


@needs_ffmpeg
def test_gifs_and_animated_webps_are_clips_too(tmp_path):
    from PIL import Image
    gif = _video(tmp_path, "a.gif", "testsrc2=s=300x200:r=10", seconds=2)
    frames = [Image.new("RGB", (120, 160), (i * 40, 0, 0)) for i in range(6)]
    webp = io.BytesIO()
    frames[0].save(webp, format="WEBP", save_all=True, append_images=frames[1:], duration=100)
    for data in (gif.read_bytes(), webp.getvalue()):
        assert _probe(normalize_clip(data).mp4, tmp_path)["size"] == (512, 512)


@needs_ffmpeg
def test_what_is_not_a_clip_is_refused(tmp_path, monkeypatch):
    source = _moving(tmp_path).read_bytes()
    with pytest.raises(ProfileError, match="still image"):
        normalize_clip(_image())
    with pytest.raises(ProfileError, match="not a readable video"):
        normalize_clip(b"not a video")
    monkeypatch.setattr(profile, "_major_version", lambda path: 7)
    with pytest.raises(ProfileError, match="too old"):
        normalize_clip(source)
    monkeypatch.setattr(profile, "_major_version", lambda path: 9)

    def stuck(arguments, **kwargs):
        raise subprocess.TimeoutExpired(arguments, kwargs.get("timeout"))
    monkeypatch.setattr(subprocess, "run", stuck)
    with pytest.raises(ProfileError, match="to convert"):
        normalize_clip(source)
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(ProfileError, match="ffmpeg is not installed"):
        normalize_clip(source)


@needs_ffmpeg
def test_a_video_as_the_avatar_gives_its_first_frame(tmp_path):
    avatar = normalize(_moving(tmp_path).read_bytes())
    assert (avatar.width, avatar.height) == (360, 360)


# ── clips in the profile ─────────────────────────────────────────────────────────────────────


@pytest.fixture
def clips(tmp_path, monkeypatch):
    """Clip sources, each stored as it is: what is tested here is the profile, not ffmpeg."""
    monkeypatch.setattr(profile, "normalize_clip", lambda data: Clip(data))
    paths = {}
    for name in ("first", "second"):
        paths[name] = tmp_path / f"{name}.mp4"
        paths[name].write_bytes(f"{name} clip".encode())
    return {name: str(path) for name, path in paths.items()}


@pytest.mark.asyncio
async def test_clips_ride_on_the_still_and_a_new_still_clears_them(adapter, clips, tmp_path):  # noqa: F811
    still, other = tmp_path / "me.png", tmp_path / "other.png"
    still.write_bytes(_image(color=(255, 0, 0)))
    other.write_bytes(_image(color=(0, 0, 255)))
    phone = await connect(adapter, adapter.keys)
    try:
        await phone.hello()
        result = await _set(avatar=str(still), avatar_clips={"idle": clips["first"], "working": clips["second"]})
        assert result["structuredContent"]["changed"] == ["avatar", "avatar_clips"]
        assert result["structuredContent"]["avatar_clips"] == ["idle", "working"]
        payload = (await phone.logged())["params"]["payload"]
        shown = payload["avatar_clips"]
        assert set(shown) == {"idle", "working"} and payload["changed"] == ["avatar", "avatar_clips"]
        assert {k: shown["idle"][k] for k in ("mime", "kind", "width", "height")} == {
            "mime": "video/mp4", "kind": "video", "width": 512, "height": 512}
        assert await phone.download(adapter, shown["working"]) == b"second clip"

        # Removing one clip keeps the other.
        result = await _set(avatar_clips={"working": None})
        assert result["structuredContent"]["avatar_clips"] == ["idle"]
        payload = (await phone.logged())["params"]["payload"]
        assert set(payload["avatar_clips"]) == {"idle"} and payload["changed"] == ["avatar_clips"]
        assert payload["avatar_clips"]["idle"]["id"] == shown["idle"]["id"]

        # A new still removes the clips in the same event.
        result = await _set(avatar=str(other))
        assert result["structuredContent"]["avatar_clips"] == []
        payload = (await phone.logged())["params"]["payload"]
        assert payload["avatar_clips"] == {} and payload["changed"] == ["avatar", "avatar_clips"]
        assert adapter.store.file(shown["idle"]["id"]) is None
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_clips_need_a_still_and_survive_a_restart(adapter, clips, tmp_path, monkeypatch):  # noqa: F811
    converted = []
    monkeypatch.setattr(profile, "normalize_clip", lambda data: converted.append(data) or Clip(data))
    latest = adapter.store.latest()
    for args in ({"avatar_clips": {"idle": clips["first"]}},
                 {"avatar_clips": {"idle": clips["first"]}, "reset_avatar": True},
                 {"avatar_clips": {"dancing": clips["first"]}}, {"avatar_clips": "idle"}):
        result = await _set(**args)
        assert result["isError"] is True, args
    assert adapter.store.latest() == latest and converted == []  # refused before any conversion
    still = tmp_path / "me.png"
    still.write_bytes(_image())
    await _set(avatar=str(still))
    await _set(avatar_clips={"working": clips["first"]})
    working = adapter._clips["working"]["file"]
    await adapter.disconnect()
    assert await adapter.connect()
    phone = await connect(adapter, adapter.keys)
    try:
        answer, _ = await phone.hello()
        shown = answer["result"]["agent"]["avatar_clips"]
        assert set(shown) == {"working"} and shown["working"]["id"] == working["id"]
        assert shown["working"]["url"].startswith("/aleph/v1/files/t_")
        result = await _set(reset_avatar=True)
        assert result["structuredContent"]["avatar_clips"] == []
        assert result["structuredContent"]["changed"] == ["avatar", "avatar_clips"]
    finally:
        await phone.close()


# ── video generation ─────────────────────────────────────────────────────────────────────────


class _Provider:
    name = "fake"

    def __init__(self, available):
        self.available = available

    def is_available(self):
        return self.available


@pytest.mark.asyncio
async def test_video_generation_is_available_only_when_a_call_would_run(adapter, monkeypatch):  # noqa: F811
    import hermes_cli.plugins
    import hermes_cli.tools_config
    from agent import video_gen_registry
    monkeypatch.setattr(hermes_cli.plugins, "_ensure_plugins_discovered", lambda: None)
    for toolsets, provider, expected in (({"video_gen"}, None, "not_configured"),
                                         ({"video_gen"}, _Provider(False), "not_configured"),
                                         (set(), _Provider(True), "not_configured"),
                                         ({"video_gen"}, _Provider(True), "available")):
        monkeypatch.setattr(hermes_cli.tools_config, "_get_platform_tools", lambda config, platform: toolsets)
        monkeypatch.setattr(video_gen_registry, "get_active_provider", lambda: provider)
        assert (await _get())["structuredContent"]["video_generation"] == expected, (toolsets, provider)
