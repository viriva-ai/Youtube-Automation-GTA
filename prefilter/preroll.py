"""VOD pre-roll for a Twitch clip (ported from hypeclips/preroll.py).

clip slug -> VOD id + offset -> small HLS slice of the VOD -> audio cross-correlation finds the exact clip start
(the API offset is unreliable: it has been the clip END, so both readings are tried) -> the footage before the clip
start is the pre-roll. Returns a reason string whenever there is no usable pre-roll, so the pre-filter can skip the clip.
"""
from __future__ import annotations
import logging
import shutil
import subprocess
from pathlib import Path

import numpy as np

log = logging.getLogger("prefilter.preroll")

ENV_RATE = 100
PROBE_SECONDS = 8.0
SLACK = 10.0
MIN_SCORE = 0.45
WEAK_SCORE, MIN_Z = 0.22, 6.0

DEFAULTS = {"enabled": True, "seconds": 14.0, "min_seconds": 10.0, "max_total_seconds": 60.0,
            "music_max_ratio": 0.0}


def settings(cfg: dict) -> dict:
    s = dict(DEFAULTS)
    s.update(cfg.get("preroll") or {})
    return s


def _duration(p: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                       capture_output=True, text=True)
    try:
        return float(r.stdout.strip() or 0)
    except ValueError:
        return 0.0


def _ffprobe(p: Path, entries: str) -> str:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", entries, "-of", "csv=p=0", str(p)],
                       capture_output=True, text=True)
    return r.stdout.strip()


def _envelope(path: Path, start: float = 0.0, dur: float | None = None) -> np.ndarray:
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", f"{start:.3f}"]
    if dur:
        cmd += ["-t", f"{dur:.3f}"]
    cmd += ["-i", str(path), "-vn", "-ac", "1", "-ar", "8000", "-f", "s16le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
    hop = 8000 // ENV_RATE
    n = len(x) // hop
    if n == 0:
        return np.zeros(0, np.float32)
    env = np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(axis=1))
    return np.log1p(env * 50.0)


def align(clip_env: np.ndarray, vod_env: np.ndarray):
    """Where does clip_env start inside vod_env? -> (seconds, normalized correlation, z-score of the peak) or None."""
    n, m = len(clip_env), len(vod_env)
    if n < ENV_RATE * 3 or m < n:
        return None
    a = clip_env - clip_env.mean()
    an = float(np.linalg.norm(a))
    if an < 1e-6:
        return None
    lags = m - n + 1
    cs = np.full(lags, -1.0)
    for i in range(lags):
        w = vod_env[i:i + n]
        w = w - w.mean()
        den = an * float(np.linalg.norm(w))
        if den >= 1e-9:
            cs[i] = float(np.dot(a, w) / den)
    best_i = int(np.argmax(cs))
    if cs[best_i] < 0:
        return None
    sd = float(cs.std()) or 1e-9
    return best_i / ENV_RATE, float(cs[best_i]), float((cs[best_i] - cs.mean()) / sd)


_PLAYLISTS: dict = {}


def vod_playlist(vod_id: str, fetch=None) -> tuple[str, dict, str]:
    """(playlist_url, headers, text) of the VOD's <=720p HLS media playlist (cached per VOD)."""
    if vod_id in _PLAYLISTS:
        return _PLAYLISTS[vod_id]
    if fetch is None:
        from yt_dlp import YoutubeDL
        with YoutubeDL({"quiet": True, "no_warnings": True, "skip_download": True, "noplaylist": True,
                        "format": "best[height<=720]/best", "socket_timeout": 20}) as ydl:
            info = ydl.extract_info(f"https://www.twitch.tv/videos/{vod_id}", download=False) or {}
        url = info.get("url") or ""
        if not url:
            raise RuntimeError("VOD has no playable stream (deleted or subscribers only)")
        headers = dict(info.get("http_headers") or {})
        text = _http_get(url, headers).decode("utf-8", "replace")
    else:
        url, headers, text = fetch(vod_id)
    _PLAYLISTS[vod_id] = (url, headers, text)
    return _PLAYLISTS[vod_id]


def _http_get(url: str, headers: dict | None = None, timeout: float = 20, tries: int = 3) -> bytes:
    import urllib.request
    last = None
    for _ in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=timeout) as r:
                return r.read()
        except Exception as e:                      # network blip: retry
            last = e
    raise RuntimeError(f"GET failed: {str(last)[:100]}")


def parse_playlist(text: str, base_url: str) -> tuple[str | None, list[tuple[float, float, str]]]:
    """-> (init segment url or None, [(start_s, duration_s, segment_url)])."""
    from urllib.parse import urljoin
    import re as _re
    init, segs, t, dur = None, [], 0.0, None
    for line in text.splitlines():
        line = line.strip()
        m = _re.match(r'#EXT-X-MAP:URI="([^"]+)"', line)
        if m:
            init = urljoin(base_url, m.group(1))
        elif line.startswith("#EXTINF:"):
            dur = float(line[8:].split(",")[0])
        elif line and not line.startswith("#") and dur is not None:
            segs.append((t, dur, urljoin(base_url, line)))
            t += dur
            dur = None
    return init, segs


def pick_segments(segs: list, start: float, end: float) -> list:
    return [sg for sg in segs if sg[0] + sg[1] > start and sg[0] < end]


def download_slice(vod_id: str, start: float, end: float, dest: Path, *, fetch=None, getter=None) -> Path:
    """Fetch just the HLS segments covering [start, end] of a VOD and remux them (yt-dlp/ffmpeg -ss on a multi-hour
    playlist hangs, so the segments are downloaded directly). The slice may begin up to one segment before `start`."""
    getter = getter or _http_get
    url, headers, text = vod_playlist(str(vod_id), fetch)
    init, segs = parse_playlist(text, url)
    if not segs:
        raise RuntimeError("empty VOD playlist")
    if start >= segs[-1][0] + segs[-1][1]:
        raise RuntimeError("clip is past the end of the VOD playlist")
    chosen = pick_segments(segs, start, end)
    if not chosen or len(chosen) > 14:
        raise RuntimeError(f"unexpected segment span ({len(chosen)})")
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    raw = dest.with_suffix(".raw")
    with raw.open("wb") as f:
        if init:
            f.write(getter(init, headers))
        for _, _, u in chosen:
            f.write(getter(u, headers))
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", str(raw), "-c", "copy", str(dest)],
                   check=True, timeout=120)
    raw.unlink(missing_ok=True)
    if _duration(dest) <= 0:
        raise RuntimeError("VOD slice is not playable")
    return dest


def find_preroll(clip: Path, vod_id: str, offset: float, clip_dur: float, pre_seconds: float, work: Path,
                 min_seconds: float = 10.0, downloader=None):
    """-> ((preroll_path, seconds, info), None) or (None, reason). Tries offset-as-end then offset-as-start."""
    downloader = downloader or download_slice
    probe = min(PROBE_SECONDS, max(4.0, clip_dur - 1.0))
    clip_env = _envelope(clip, 0.0, probe)
    reason = "alignment failed"
    for mode, guess in (("offset_is_end", offset - clip_dur), ("offset_is_start", offset)):
        guess = max(0.0, guess)
        lead = min(guess, pre_seconds + 3.0)
        s0 = guess - lead
        end = guess + probe + SLACK
        sl = work / f"slice_{mode}.mp4"
        try:
            downloader(vod_id, s0, end, sl)
        except Exception as e:
            log.info("VOD slice failed (%s): %s", mode, str(e)[:160])
            return None, f"VOD slice unavailable ({mode}: {str(e)[:80]})"
        res = align(clip_env, _envelope(sl))
        if not res or not (res[1] >= MIN_SCORE or (res[1] >= WEAK_SCORE and res[2] >= MIN_Z)):
            log.info("alignment %s rejected: %s", mode, res)
            continue
        at, score, _z = res
        pre = min(pre_seconds, at)
        if pre < min_seconds:
            reason = f"only {pre:.1f}s of earlier footage (clip at start of VOD or VOD end)"
            continue
        out = work / "preroll.mp4"
        subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-ss", f"{at - pre:.3f}", "-t", f"{pre - 0.04:.3f}",
                        "-i", str(sl), "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-c:a", "aac", "-b:a", "192k",
                        str(out)], check=True)
        return (out, round(_duration(out), 2),
                {"mode": mode, "score": round(score, 3), "vod_start": round(guess - pre, 2)}), None
    return None, reason


def concat(pre: Path, clip: Path, out: Path) -> Path:
    w, h = (_ffprobe(clip, "stream=width,height").split(",") + ["", ""])[:2]
    fps = _ffprobe(clip, "stream=r_frame_rate") or "30/1"
    num, _, den = fps.partition("/")
    rate = (float(num) / float(den or 1)) if num else 30.0
    rate = min(max(rate, 24.0), 60.0)
    vf = (f"[0:v]scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={rate:g}[v0];"
          f"[1:v]scale={w}:{h},setsar=1,fps={rate:g}[v1];"
          "[0:a]aresample=48000,aformat=channel_layouts=stereo[a0];[1:a]aresample=48000,aformat=channel_layouts=stereo[a1];"
          "[v0][a0][v1][a1]concat=n=2:v=1:a=1[v][a]")
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", str(pre), "-i", str(clip), "-filter_complex", vf,
                    "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-c:a", "aac",
                    "-b:a", "192k", "-movflags", "+faststart", str(out)], check=True)
    return out


def build_source(cfg: dict, clip: Path, vod_id: str | None, vod_offset: float | None, work: Path,
                 yamnet: str | Path | None = None, downloader=None, music_fn=None) -> dict:
    """Stitch pre-roll + clip into work/source.mp4 (clip kept as work/source_clip.mp4).

    -> {"ok": True, "preroll_seconds", ...info} or {"ok": False, "reason": str}. Never raises.
    """
    s = settings(cfg)
    try:
        if not vod_id or vod_offset is None:
            return {"ok": False, "reason": "no VOD for this clip (deleted, sub-only or no offset)"}
        clip_dur = _duration(clip)
        if clip_dur <= 0:
            return {"ok": False, "reason": "unreadable clip"}
        budget = min(float(s["seconds"]), float(s["max_total_seconds"]) - clip_dur)
        if budget < float(s["min_seconds"]):
            return {"ok": False, "reason": f"clip already {clip_dur:.0f}s, no room for pre-roll"}
        work.mkdir(parents=True, exist_ok=True)
        found, why = find_preroll(clip, str(vod_id), float(vod_offset), clip_dur, budget, work,
                                  float(s["min_seconds"]), downloader)
        if not found:
            return {"ok": False, "reason": why}
        pre_path, pre_len, info = found
        if music_fn is None:
            from .media import scan_music
            model = yamnet or (cfg.get("models") or {}).get("yamnet")
            music_fn = (lambda p: scan_music(p, model)) if model else (lambda p: {"music_ratio": 0.0, "segments": []})
        mus = music_fn(pre_path)
        mr = float(mus.get("music_ratio") or 0.0)
        trimmed = 0.0
        if mr > float(s["music_max_ratio"]):
            # music only near the start of the pre-roll: drop that part if >= min_seconds of clean footage remains
            last_end = max((float(sg[1]) for sg in mus.get("segments") or []), default=pre_len)
            keep_from = last_end + 0.3
            if pre_len - keep_from < float(s["min_seconds"]):
                return {"ok": False, "reason": f"music in pre-roll ({mr:.0%})", "music": True}
            cut = work / "preroll_clean.mp4"
            subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-ss", f"{keep_from:.3f}", "-i", str(pre_path),
                            "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-c:a", "aac", "-b:a", "192k", str(cut)],
                           check=True)
            pre_path, trimmed = cut, keep_from
            pre_len = round(_duration(cut), 2)
        merged = work / "source.mp4"
        concat(pre_path, clip, merged)
        shutil.copy(clip, work / "source_clip.mp4")
        return {"ok": True, "preroll_seconds": pre_len, "vod_id": str(vod_id), "clip_seconds": round(clip_dur, 2),
                "preroll_music_ratio": round(mr, 3), "music_trimmed_seconds": round(trimmed, 2), **info}
    except Exception as e:
        log.warning("pre-roll failed: %s", str(e)[:200])
        return {"ok": False, "reason": f"error: {str(e)[:120]}", "error": True}
