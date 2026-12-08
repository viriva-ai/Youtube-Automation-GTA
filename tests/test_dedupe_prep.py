"""Moment dedupe, pre-roll gating and reaction screens in the pre-filter."""
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from prefilter import dedupe as DD
from prefilter import preroll as PR
from prefilter import run as R
from prefilter.media import reaction_stats


# ---------------------------------------------------------------- dedupe
def test_find_duplicate_by_vod_window_and_slug():
    rows = DD.record([], "A", "99", 1000.0, "rubius")
    assert DD.find_duplicate(rows, "B", "99", 1080.0)           # within 90 s
    assert DD.find_duplicate(rows, "B", "99", 910.0)
    assert not DD.find_duplicate(rows, "B", "99", 1091.0)        # outside window
    assert not DD.find_duplicate(rows, "B", "100", 1000.0)       # other VOD
    assert DD.find_duplicate(rows, "A", None, None)              # same slug


def test_sent_state_roundtrip_and_prune(tmp_path):
    now = time.time()
    rows = DD.record([], "old", "1", 5.0, now=now - 15 * 86400)
    rows = DD.record(rows, "new", "2", 5.0, now=now - 86400)
    p = DD.save_sent(tmp_path / "state" / "sent_moments.json", rows, 14, now=now)
    got = DD.load_sent(p)
    assert [r["slug"] for r in got] == ["new"]
    assert DD.load_sent(tmp_path / "missing.json") == []


# ---------------------------------------------------------------- pre-roll gate
def _wav(path: Path, x: np.ndarray, sr=16000):
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-f", "s16le", "-ar", str(sr), "-ac", "1",
                    "-i", "-", str(path)], input=pcm.tobytes(), check=True)


def test_build_source_reasons(tmp_path):
    cfg = {}
    clip = tmp_path / "c.wav"
    _wav(clip, np.zeros(16000 * 20))
    assert "no VOD" in PR.build_source(cfg, clip, None, None, tmp_path / "p")["reason"]
    long_clip = tmp_path / "long.wav"
    _wav(long_clip, np.zeros(16000 * 55))
    assert "no room" in PR.build_source(cfg, long_clip, "1", 100.0, tmp_path / "p2")["reason"]

    def broken(vod, a, b, dest):
        raise RuntimeError("HTTP 403 subscribers only")
    r = PR.build_source(cfg, clip, "1", 100.0, tmp_path / "p3")
    assert r["ok"] is False                                      # real network is not used: any failure is a clean reason


def test_find_preroll_slice_failure_is_a_reason(tmp_path):
    clip = tmp_path / "c.wav"
    _wav(clip, np.random.default_rng(1).normal(0, 0.1, 16000 * 20))

    def broken(vod, a, b, dest):
        raise RuntimeError("VOD gone")
    found, why = PR.find_preroll(clip, "1", 100.0, 20.0, 14.0, tmp_path, 10.0, downloader=broken)
    assert found is None and "unavailable" in why


def test_find_preroll_aligns_and_requires_min_seconds(tmp_path):
    rng = np.random.default_rng(7)
    vod = rng.normal(0, 0.05, 16000 * 40)
    vod[16000 * 18: 16000 * 38] *= np.repeat(rng.uniform(0.2, 3.0, 20), 16000)   # distinctive loudness shape
    clip_x = vod[16000 * 18: 16000 * 38]
    clip = tmp_path / "c.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=black:s=64x64:d=20:r=10",
                    "-f", "s16le", "-ar", "16000", "-ac", "1", "-i", "-", "-shortest", "-c:v", "libx264", "-c:a", "aac", str(clip)],
                   input=(np.clip(clip_x, -1, 1) * 32767).astype(np.int16).tobytes(), check=True)

    def fake_slice(vod_id, a, b, dest):
        seg = vod[int(a * 16000): int(b * 16000)]
        _wav(Path(dest), seg)
        return Path(dest)
    # clip starts at 18 s in the VOD; VOD offset is the clip END (38 s) -> 18 s of earlier footage exist (>= 10 s)
    found, why = PR.find_preroll(clip, "1", 38.0, 20.0, 14.0, tmp_path / "a", 10.0, downloader=lambda *a: (
        (tmp_path / "a").mkdir(exist_ok=True), fake_slice(*a))[1])
    assert found is not None, why
    assert found[1] >= 10.0
    # offset guess puts only 10 s of footage before the clip, and 12 s are required -> skipped
    (tmp_path / "b").mkdir()
    found2, why2 = PR.find_preroll(clip, "1", 25.0, 20.0, 14.0, tmp_path / "b", 12.0, downloader=lambda *a: (
        (tmp_path / "b").mkdir(exist_ok=True), fake_slice(*a))[1])
    assert found2 is None and "earlier footage" in why2


# ---------------------------------------------------------------- reaction
def test_reaction_spike_and_dead_tail(tmp_path):
    rng = np.random.default_rng(3)
    flat = rng.normal(0, 0.05, 16000 * 12)
    p = tmp_path / "flat.wav"
    _wav(p, flat)
    assert reaction_stats(p)["spike_ratio"] < 1.5
    spiky = flat.copy()
    spiky[16000 * 6: 16000 * 7] *= 5
    p2 = tmp_path / "spiky.wav"
    _wav(p2, spiky)
    assert reaction_stats(p2)["spike_ratio"] > 2.0
    dead = spiky.copy()
    dead[-16000 * 7:] = 0
    p3 = tmp_path / "dead.wav"
    _wav(p3, dead)
    assert reaction_stats(p3)["tail_silent_ratio"] >= 0.85


# ---------------------------------------------------------------- orchestration
def _cand(slug, vod, off, score=0.5, path=None):
    return {"slug": slug, "url": f"https://www.twitch.tv/x/clip/{slug}", "channel": "x", "score": score,
            "vod_id": vod, "vod_offset": off, "_clip_path": str(path) if path else None}


def _cfg(tmp_path, **over):
    cfg = {"_base_dir": str(tmp_path), "dedupe": {"enabled": True, "state_file": "state/sent_moments.json"},
           "preroll": {"enabled": True, "require": True}, "prep": {"enabled": False}}
    cfg.update(over)
    return cfg


def test_filter_dedupes_same_moment_within_pass_and_across_runs(tmp_path):
    cfg = _cfg(tmp_path, preroll={"enabled": False})
    rejected, notes = [], {}
    cands = [_cand("A", "9", 1000.0), _cand("B", "9", 1050.0), _cand("C", "9", 5000.0)]
    out = R._filter_and_prep(cands, cfg, 3, tmp_path, rejected, notes, update_state=True, publish=False)
    assert [c["slug"] for c in out] == ["A", "C"]
    assert "duplicate" in rejected[0]["_reject"]
    # next run: both A-like and C-like moments are already sent
    out2 = R._filter_and_prep([_cand("D", "9", 1010.0), _cand("E", "9", 9000.0)], cfg, 3, tmp_path, [], {},
                              update_state=True, publish=False)
    assert [c["slug"] for c in out2] == ["E"]
    saved = json.loads((tmp_path / "state" / "sent_moments.json").read_text())
    assert len(saved["moments"]) == 3


def test_dry_run_does_not_write_sent_state(tmp_path):
    cfg = _cfg(tmp_path, preroll={"enabled": False})
    R._filter_and_prep([_cand("A", "9", 1.0)], cfg, 3, tmp_path, [], {}, update_state=False, publish=False)
    assert not (tmp_path / "state" / "sent_moments.json").exists()


def test_filter_skips_clips_without_usable_preroll(tmp_path, monkeypatch):
    clip = tmp_path / "w" / "A" / "source.mp4"
    clip.parent.mkdir(parents=True)
    clip.write_bytes(b"x")
    monkeypatch.setattr(R.PR, "build_source", lambda *a, **k: {"ok": False, "reason": "VOD slice unavailable"})
    rejected = []
    out = R._filter_and_prep([_cand("A", "9", 1.0, path=clip)], _cfg(tmp_path), 3, tmp_path, rejected, {},
                             update_state=True, publish=False)
    assert out == [] and "no usable pre-roll" in rejected[0]["_reject"]
    # not recorded as sent, so a later copy of the moment is still eligible
    assert not (tmp_path / "state" / "sent_moments.json").exists()


def test_cap_and_package_in_payload(tmp_path, monkeypatch):
    clip = tmp_path / "w" / "A" / "source.mp4"
    clip.parent.mkdir(parents=True)
    clip.write_bytes(b"x")
    monkeypatch.setattr(R.PR, "build_source", lambda *a, **k: {"ok": True, "preroll_seconds": 13.9})
    monkeypatch.setattr(R, "_attach_package", lambda c, *a, **k: c.update(
        _package={"url": "https://api.github.com/repos/o/r/releases/assets/1", "preroll_seconds": 13.9},
        _metrics={"spike_ratio": 3.1}))
    cfg = _cfg(tmp_path, prep={"enabled": True})
    cands = [_cand("A", "9", 1.0, path=clip), _cand("B", "8", 1.0, path=clip), _cand("C", "7", 1.0, path=clip)]
    out = R._filter_and_prep(cands, cfg, 2, tmp_path, [], {}, update_state=False, publish=False)
    assert [c["slug"] for c in out] == ["A", "B"]
    p = R.payload_clip(out[0])
    assert p["package"]["url"].endswith("/assets/1") and p["metrics"]["spike_ratio"] == 3.1 and p["preroll_seconds"] == 13.9


def test_prep_failure_still_sends_clip_without_package(tmp_path, monkeypatch):
    clip = tmp_path / "w" / "A" / "source.mp4"
    clip.parent.mkdir(parents=True)
    clip.write_bytes(b"x")
    monkeypatch.setattr(R.PR, "build_source", lambda *a, **k: {"ok": True, "preroll_seconds": 12.0})

    def boom(*a, **k):
        raise RuntimeError("whisper exploded")
    monkeypatch.setattr(R, "_attach_package", boom)
    out = R._filter_and_prep([_cand("A", "9", 1.0, path=clip)], _cfg(tmp_path, prep={"enabled": True}), 3, tmp_path,
                             [], {}, update_state=False, publish=False)
    assert len(out) == 1 and "package" not in R.payload_clip(out[0])


# ---------------------------------------------------------------- direct HLS slice
PLAYLIST = '#EXTM3U\n#EXT-X-MAP:URI="init-0.mp4"\n' + "".join(f"#EXTINF:10.000,\n{i}.mp4\n" for i in range(30))


def test_parse_and_pick_segments():
    init, segs = PR.parse_playlist(PLAYLIST, "https://cdn.example/v/index.m3u8")
    assert init == "https://cdn.example/v/init-0.mp4" and len(segs) == 30
    assert segs[3] == (30.0, 10.0, "https://cdn.example/v/3.mp4")
    got = PR.pick_segments(segs, 95.0, 140.0)
    assert [round(g[0]) for g in got] == [90, 100, 110, 120, 130]


def test_download_slice_past_end_and_fetch_failures(tmp_path):
    PR._PLAYLISTS.clear()
    fetch = lambda vod: ("https://cdn.example/v/index.m3u8", {}, PLAYLIST)
    with pytest.raises(RuntimeError, match="past the end"):
        PR.download_slice("v1", 400.0, 440.0, tmp_path / "s.mp4", fetch=fetch, getter=lambda *a: b"")
    calls = []

    def getter(url, headers):
        calls.append(url)
        raise RuntimeError("GET failed")
    with pytest.raises(RuntimeError):
        PR.download_slice("v1", 95.0, 140.0, tmp_path / "s.mp4", fetch=fetch, getter=getter)
    assert calls[0].endswith("init-0.mp4")
    PR._PLAYLISTS.clear()


def _synthetic_vod(tmp_path):
    rng = np.random.default_rng(7)
    vod = rng.normal(0, 0.05, 16000 * 40)
    vod[16000 * 18: 16000 * 38] *= np.repeat(rng.uniform(0.2, 3.0, 20), 16000)
    clip = tmp_path / "c.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=black:s=64x64:d=20:r=10",
                    "-f", "s16le", "-ar", "16000", "-ac", "1", "-i", "-", "-shortest", "-c:v", "libx264", "-c:a", "aac", str(clip)],
                   input=(np.clip(vod[16000 * 18: 16000 * 38], -1, 1) * 32767).astype(np.int16).tobytes(), check=True)

    def fake_slice(vod_id, a, b, dest):
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        seg = vod[int(a * 16000): int(b * 16000)]
        subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                        f"color=c=black:s=64x64:d={len(seg) / 16000:.2f}:r=10", "-f", "s16le", "-ar", "16000", "-ac", "1",
                        "-i", "-", "-shortest", "-c:v", "libx264", "-c:a", "aac", "-f", "mp4", str(dest)],
                       input=(np.clip(seg, -1, 1) * 32767).astype(np.int16).tobytes(), check=True)
        return dest
    return clip, fake_slice


def test_build_source_trims_music_at_start_or_rejects(tmp_path):
    clip, dl = _synthetic_vod(tmp_path)
    ok = PR.build_source({}, clip, "1", 38.0, tmp_path / "a", downloader=dl,
                         music_fn=lambda p: {"music_ratio": 0.15, "segments": [(0.0, 2.0, 0.9)]})
    assert ok["ok"] and 10.0 <= ok["preroll_seconds"] < 14.0 and ok["music_trimmed_seconds"] == pytest.approx(2.3)
    assert (tmp_path / "a" / "source.mp4").exists()
    bad = PR.build_source({}, clip, "1", 38.0, tmp_path / "b", downloader=dl,
                          music_fn=lambda p: {"music_ratio": 0.4, "segments": [(0.0, 6.0, 0.9)]})
    assert not bad["ok"] and "music" in bad["reason"]
    clean = PR.build_source({}, clip, "1", 38.0, tmp_path / "c2", downloader=dl,
                            music_fn=lambda p: {"music_ratio": 0.0, "segments": []})
    assert clean["ok"] and clean["music_trimmed_seconds"] == 0 and clean["preroll_seconds"] >= 13.5
