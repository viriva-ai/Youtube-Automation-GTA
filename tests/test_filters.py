"""Unit tests for cheap pre-filter checks (no network)."""
from __future__ import annotations
import json
import subprocess
from pathlib import Path

import pytest

from prefilter.channels import check_channel, permitted_channels, twitch_login
from prefilter.config import load_config
from prefilter.discover import (
    boost_score, duration_ok, hype_score, is_gta, leaked_title, passes_meta_filters, clip_slug,
)
from prefilter.media import music_ratio, music_segments, silence_stats, media_duration
from prefilter.state import add_seen, load_seen, save_seen


def test_is_gta_and_leaks():
    assert is_gta("GTA 6 prologue crash")
    assert is_gta("Grand Theft Auto VI")
    assert is_gta("", "GTA VI")
    assert not is_gta("Minecraft hardcore")
    assert not is_gta("GTA 5 compilation")
    assert leaked_title("GTA 6 leaked ending")
    assert leaked_title("watch the leaked ending")
    assert not leaked_title("not ending the stream yet")


def test_duration_ok():
    s = {"min_duration": 10, "max_duration": 60}
    assert duration_ok({"duration": 30, "kind": "clip"}, s)
    assert duration_ok({"duration": 8, "kind": "clip"}, s) is False
    assert duration_ok({"duration": 90, "kind": "clip"}, s) is False
    assert duration_ok({"duration": 3600, "kind": "vod"}, s)
    assert duration_ok({"kind": "clip"}, s)  # unknown kept


def test_meta_filters_drop_junk_keep_gta():
    s = {"min_duration": 10, "max_duration": 60, "min_views": 3}
    ch = {"name": "rubius", "permission": {"status": "tolerated"}}
    ok, why = passes_meta_filters(
        {"kind": "clip", "title": "Rubius crashes in GTA 6", "duration": 28, "views": 40,
         "game": "Grand Theft Auto VI", "_hydrated": True}, ch, s)
    assert ok, why
    ok, why = passes_meta_filters(
        {"kind": "clip", "title": "full cutscene of the story", "duration": 30, "views": 10}, ch, s)
    assert not ok and "cutscene" in why
    ok, why = passes_meta_filters(
        {"kind": "clip", "title": "NSFW shower scene", "duration": 20, "views": 10}, ch, s)
    assert not ok and "nsfw" in why
    ok, why = passes_meta_filters(
        {"kind": "clip", "title": "GTA 6 leaked ending", "duration": 20, "views": 10}, ch, s)
    assert not ok and "leaked" in why
    ok, why = passes_meta_filters(
        {"kind": "clip", "title": "Just Chatting bits", "duration": 20, "views": 10,
         "game": "Just Chatting", "_hydrated": True}, ch, s)
    assert not ok and "not GTA" in why
    ok, why = passes_meta_filters(
        {"kind": "clip", "title": "ok", "duration": 20, "views": 10, "clipper_reupload": True}, ch, s)
    assert not ok and "re-upload" in why


def test_hype_and_boost():
    c = {"title": "Jason crash in GTA 6", "views": 800, "timestamp": 0}
    assert hype_score(c, now=3600) > 0.3
    assert boost_score(c, ["jason", "mandy"]) >= 0.9
    assert boost_score({"title": "random crash"}, ["jason", "mandy"]) == 0.0


def test_music_ratio_from_tags():
    # 2s of music in a 10s clip
    tags = {
        "t": [0.48, 0.96, 1.44, 1.92, 2.40, 2.88, 3.36],
        "music": [0.8, 0.8, 0.8, 0.1, 0.1, 0.1, 0.1],
        "speech": [0.1, 0.1, 0.1, 0.4, 0.4, 0.4, 0.4],
    }
    segs = music_segments(tags)
    assert segs
    assert 0.1 < music_ratio(tags, 10.0) < 0.5
    quiet = {"t": [0.48, 0.96], "music": [0.05, 0.05], "speech": [0.7, 0.8]}
    assert music_segments(quiet) == []
    assert music_ratio(quiet, 5.0) == 0.0


def test_seen_slug_state(tmp_path):
    p = tmp_path / "seen.json"
    assert load_seen(p) == set()
    save_seen(p, {"abc", "def"})
    assert load_seen(p) == {"abc", "def"}
    add_seen(p, "ghi")
    assert "ghi" in load_seen(p)
    data = json.loads(p.read_text())
    assert data["slugs"] == ["abc", "def", "ghi"]
    assert data["updated_at"]


def test_permitted_channels_skip_blocked_and_unconfirmed():
    cfg = load_config()
    chans = permitted_channels(cfg)
    names = {c["name"].lower() for c in chans}
    assert "lysium" not in names
    assert "rubius" in names or any(c.get("display_name", "").lower() == "rubius" for c in chans)
    assert "caseoh_" in names
    # unconfirmed in the live config should be out
    assert "kreekcraft" not in names
    # tolerated allowed
    rub = next(c for c in chans if c["name"].lower() == "rubius")
    ok, _ = check_channel(rub, True)
    assert ok
    ok, why = check_channel(rub, False)
    assert not ok
    assert twitch_login(rub) == "rubius"


def _make_video(path: Path, seconds: int, color: str, tone: str | None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    vf = f"color=c={color}:s=320x240:d={seconds}"
    cmd = ["ffmpeg", "-y", "-f", "lavfi", "-i", vf]
    if tone:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}", "-shortest"]
    else:
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-shortest"]
    cmd += ["-c:v", "libx264", "-t", str(seconds), "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip(f"ffmpeg not available: {r.stderr[-200:]}")
    return path


def test_silence_and_duration_on_synthetic(tmp_path):
    silent = _make_video(tmp_path / "silent.mp4", 3, "black", tone=None)
    assert media_duration(silent) == pytest.approx(3, abs=0.3)
    st = silence_stats(silent)
    assert st["available"]
    assert st["silent_ratio"] >= 0.9 or st["rms"] < 0.004
    beeping = _make_video(tmp_path / "beep.mp4", 3, "gray", tone="sine")
    st2 = silence_stats(beeping)
    assert st2["available"]
    assert st2["rms"] > 0.01
    assert st2["silent_ratio"] < 0.5


def test_clip_slug():
    assert clip_slug({"clip_id": "Foo-bar", "slug": ""}) == "Foo-bar"
    assert clip_slug({"slug": "abc"}) == "abc"
    url = "https://www.twitch.tv/rubius/clip/CreativeInquisitiveJamShazBotstix-WfZAPqce9ZNcqFmO"
    assert clip_slug({"slug": "3179913479", "clip_id": "3179913479", "url": url}) == (
        "CreativeInquisitiveJamShazBotstix-WfZAPqce9ZNcqFmO"
    )
