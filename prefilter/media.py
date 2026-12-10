"""Cheap media screens: silence, YAMNet music, dark/menu frames, NudeNet nudity."""
from __future__ import annotations
import logging
import subprocess
from pathlib import Path

import numpy as np

log = logging.getLogger("prefilter.media")

HOP = 0.48
MUSIC_IDX = list(range(132, 277)) + list(range(24, 32))
SPEECH_IDX = [0, 1, 2, 3, 4]
NSFW_EXPOSED = {"FEMALE_BREAST_EXPOSED", "FEMALE_GENITALIA_EXPOSED", "MALE_GENITALIA_EXPOSED",
                "BUTTOCKS_EXPOSED", "ANUS_EXPOSED"}
NSFW_SUGGESTIVE = {"FEMALE_BREAST_COVERED", "BUTTOCKS_COVERED", "FEMALE_GENITALIA_COVERED"}

_sess = None
_sess_path = None


def media_duration(path: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True)
    return float(r.stdout.strip() or 0)


def load_audio_16k(path: Path) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path), "-vn", "-ac", "1",
         "-ar", "16000", "-f", "s16le", "-"],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0


def silence_stats(path: Path, window_s: float = 0.5, silent_rms: float = 0.008) -> dict:
    """Near-silent if most short windows have very low RMS, or there is no audio."""
    try:
        x = load_audio_16k(path)
    except Exception as e:
        log.warning("audio decode failed for %s: %s", path, e)
        return {"available": False, "silent": True, "reason": "no audio", "silent_ratio": 1.0, "rms": 0.0}
    if x.size < 1600:
        return {"available": True, "silent": True, "reason": "too short", "silent_ratio": 1.0, "rms": 0.0}
    hop = max(1, int(16000 * window_s))
    rms_vals = []
    for i in range(0, len(x) - hop + 1, hop):
        w = x[i:i + hop]
        rms_vals.append(float(np.sqrt(np.mean(w * w))))
    if not rms_vals:
        rms_vals = [float(np.sqrt(np.mean(x * x)))]
    overall = float(np.sqrt(np.mean(x * x)))
    silent_ratio = sum(1 for v in rms_vals if v < silent_rms) / max(len(rms_vals), 1)
    run = longest = 0
    for v in rms_vals:
        run = run + 1 if v < silent_rms else 0
        longest = max(longest, run)
    return {
        "available": True,
        "silent": False,  # filled by apply_filters
        "silent_ratio": round(silent_ratio, 3),
        "rms": round(overall, 5),
        "n_windows": len(rms_vals),
        "longest_silence": round(longest * window_s, 2),
    }


def reaction_stats(path: Path, win_s: float = 0.25, tail_s: float = 6.0, silent_rms: float = 0.015) -> dict:
    """Loudness spike + tail energy from short-window RMS. peak is the loudest 0.5 s, median is over non-silent windows."""
    try:
        x = load_audio_16k(path)
    except Exception as e:
        return {"available": False, "error": str(e)[:200]}
    hop = int(16000 * win_s)
    n = len(x) // hop
    if n < 4:
        return {"available": False, "error": "too short"}
    r = np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(axis=1))
    sm = np.convolve(r, np.ones(2) / 2, mode="valid")          # 0.5 s smoothing
    active = r[r > silent_rms / 2]
    median_active = float(np.median(active)) if active.size else 0.0
    peak = float(sm.max())
    k = max(1, int(tail_s / win_s))
    tail = r[-k:]
    return {
        "available": True,
        "peak_rms": round(peak, 4),
        "median_active_rms": round(median_active, 4),
        "spike_ratio": round(peak / median_active, 2) if median_active > 1e-6 else 0.0,
        "peak_at": round((int(np.argmax(sm)) + 1) * win_s, 2),
        "tail_silent_ratio": round(float((tail < silent_rms).mean()), 3),
        "tail_rms": round(float(np.sqrt((tail ** 2).mean())), 4),
        # share of 0.25 s windows at >= 2x the median active loudness (shouting / bursts, not one bang)
        "burst_ratio": round(float((r >= 2.0 * median_active).mean()), 3) if median_active > 1e-6 else 0.0,
    }


def _yamnet(model_path: str | Path):
    global _sess, _sess_path
    path = str(model_path)
    if _sess is None or _sess_path != path:
        import onnxruntime as ort
        if not Path(path).exists():
            raise FileNotFoundError(f"YAMNet model missing: {path}")
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        _sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        _sess_path = path
    return _sess


def audio_tags(x: np.ndarray, model_path: str | Path) -> dict:
    if len(x) < 1600:
        return {"t": [], "music": [], "speech": []}
    sc = _yamnet(model_path).run(None, {"waveform": x.astype(np.float32)})[0]
    t = [round(i * HOP + 0.48, 2) for i in range(len(sc))]
    mx = lambda idx: [round(float(v), 3) for v in sc[:, idx].max(1)]
    return {"t": t, "music": mx(MUSIC_IDX), "speech": mx(SPEECH_IDX)}


def music_segments(tags: dict, thr: float = 0.30, min_len: float = 1.0, speech_override: float = 0.6):
    segs, cur = [], None
    for t, m, s in zip(tags["t"], tags["music"], tags["speech"]):
        hit = m >= thr and (m >= s * 0.8 or m >= speech_override)
        if hit:
            a, b = t - 0.48, t + 0.48
            if cur and a <= cur[1]:
                cur = [cur[0], b, max(cur[2], m)]
            else:
                if cur:
                    segs.append(cur)
                cur = [a, b, m]
        elif cur:
            segs.append(cur)
            cur = None
    if cur:
        segs.append(cur)
    return [(round(max(0.0, a), 2), round(b, 2), round(p, 3)) for a, b, p in segs if b - a >= min_len]


def music_ratio(tags: dict, dur: float, **kw) -> float:
    return round(sum(b - a for a, b, _ in music_segments(tags, **kw)) / max(dur, 0.1), 3)


def scan_music(path: Path, model_path: str | Path) -> dict:
    dur = media_duration(path)
    try:
        x = load_audio_16k(path)
        tags = audio_tags(x, model_path)
    except Exception as e:
        log.warning("music scan failed for %s: %s", path, e)
        return {"available": False, "music_ratio": 0.0, "segments": [], "error": str(e)[:200]}
    segs = music_segments(tags)
    return {"available": True, "music_ratio": music_ratio(tags, dur), "segments": segs, "duration": dur}


def sample_frames(path: Path, fps: float = 1.0, width: int = 320) -> tuple[np.ndarray, float]:
    pr = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
         "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    ).stdout.strip().split("\n")[0]
    sw, sh = (int(v) for v in pr.split(",")[:2])
    h = int(round(width * sh / sw / 2) * 2) or 2
    raw = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path), "-vf",
         f"fps={fps},scale={width}:{h}", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"],
        capture_output=True, check=True,
    ).stdout
    n = len(raw) // (width * h * 3)
    if n <= 0:
        return np.zeros((0, h, width, 3), np.uint8), fps
    return np.frombuffer(raw[:n * width * h * 3], np.uint8).reshape(n, h, width, 3), fps


def letterboxed(frames: np.ndarray) -> list[int]:
    H = frames.shape[1]
    k = max(2, int(H * 0.07))
    out = []
    for f in frames:
        g = f.mean(2)
        top, bot, mid = g[:k], g[-k:], g[k:-k]
        out.append(int(top.mean() < 10 and bot.mean() < 10 and top.std() < 6 and bot.std() < 6 and mid.mean() > 25))
    return out


def hud_presence(frames: np.ndarray) -> list[float] | None:
    n, H, W = frames.shape[:3]
    y0, x1 = int(H * 0.66), int(W * 0.32)
    if n == 0 or y0 >= H or x1 <= 2:
        return None
    reg = frames[:, y0:, :x1].mean(3).astype(np.float32)
    gx = np.abs(np.diff(reg, axis=2))[:, :-1, :]
    gy = np.abs(np.diff(reg, axis=1))[:, :, :-1]
    e = gx + gy
    mean_e = e.mean(0)
    thr = np.percentile(mean_e, 99)
    mask = mean_e >= thr
    if mask.sum() < 20 or thr < 6:
        return None
    s = e[:, mask].mean(1)
    ref = np.percentile(s, 80) + 1e-3
    return [round(float(v / ref), 2) for v in s]


def frame_screens(path: Path, fps: float = 1.0) -> dict:
    """Dark-frame and menu/cutscene heuristics on low-res 1 fps samples."""
    try:
        frames, f = sample_frames(path, fps=fps, width=320)
    except Exception as e:
        log.warning("frame sample failed for %s: %s", path, e)
        return {"available": False, "error": str(e)[:200]}
    n = len(frames)
    if n == 0:
        return {"available": False, "error": "no frames"}
    bright = [float(fr.mean(2).mean()) for fr in frames]
    dark_ratio = round(sum(1 for b in bright if b < 35) / n, 3)
    lbox = letterboxed(frames)
    hud = hud_presence(frames)
    cutscene = [int(lbox[i] or (hud is not None and hud[i] < 0.35)) for i in range(n)]
    cutscene_ratio = round(sum(cutscene) / n, 3)
    if n >= 2:
        diffs = [float(np.mean(np.abs(frames[i].astype(np.int16) - frames[i - 1].astype(np.int16))))
                 for i in range(1, n)]
        static_ratio = round(sum(1 for d in diffs if d < 4.0) / max(len(diffs), 1), 3)
    else:
        static_ratio = 0.0
    tail_n = min(len(diffs), 6) if n >= 2 else 0
    tail_static_ratio = round(sum(1 for d in diffs[-tail_n:] if d < 4.0) / tail_n, 3) if tail_n else 0.0
    # menu: almost no motion and no GTA HUD
    no_hud = hud is None or (sum(1 for v in hud if v < 0.35) / max(len(hud), 1) >= 0.7)
    menu_ratio = static_ratio if no_hud else 0.0
    return {
        "available": True,
        "n_frames": n,
        "dark_ratio": dark_ratio,
        "cutscene_ratio": cutscene_ratio,
        "static_ratio": static_ratio,
        "tail_static_ratio": tail_static_ratio,
        "menu_ratio": round(menu_ratio, 3),
        "mean_brightness": round(float(np.mean(bright)), 1),
        "motion": round(float(np.mean(diffs)), 2) if n >= 2 and diffs else 0.0,
    }


def nsfw_scan(path: Path, fps: float = 0.5, score: float = 0.45, width: int = 640) -> dict:
    try:
        from nudenet import NudeDetector
    except Exception:
        return {"available": False}
    try:
        frames, f = sample_frames(path, fps=fps, width=width)
    except Exception as e:
        return {"available": False, "error": str(e)[:200]}
    try:
        det = NudeDetector()
    except Exception as e:
        log.warning("NudeNet init failed: %s", e)
        return {"available": False, "error": str(e)[:200]}
    exp, sug = [], []
    for x in frames:
        raw = det.detect(np.ascontiguousarray(x)) or []
        cl = set()
        for o in raw:
            if o.get("score", 0) < score:
                continue
            cl.add(o.get("class") or o.get("label") or "")
        exp.append(int(bool(cl & NSFW_EXPOSED)))
        sug.append(int(bool(cl & NSFW_SUGGESTIVE)))
    n = max(1, len(frames))
    return {
        "available": True,
        "fps": f,
        "exposed_ratio": round(sum(exp) / n, 3),
        "suggestive_ratio": round(sum(sug) / n, 3),
    }


def apply_filters(path: Path, cfg: dict, yamnet_path: str | Path | None = None) -> dict:
    """Run all media screens. -> {ok, reject, flags, details}."""
    fcfg = cfg.get("filters") or {}
    path = Path(path)
    details: dict = {}
    reject, flags = [], []

    dur = media_duration(path)
    details["duration"] = round(dur, 2)
    ds = cfg.get("deepsearch") or {}
    lo, hi = float(ds.get("min_duration", 10)), float(ds.get("max_duration", 60))
    if dur and not (lo <= dur <= hi + 5):
        reject.append(f"duration {dur:.1f}s")

    sil = silence_stats(path, silent_rms=float(fcfg.get("silent_rms", 0.008)))
    details["silence"] = sil
    if sil.get("available") and (
        sil["silent_ratio"] >= float(fcfg.get("silent_window_ratio", 0.90))
        or sil.get("rms", 1) < float(fcfg.get("silent_rms", 0.008)) / 2
    ):
        reject.append(f"near-silent (ratio {sil['silent_ratio']:.0%}, rms {sil.get('rms')})")
        sil["silent"] = True
    elif sil.get("available") and (
        sil["silent_ratio"] >= float(fcfg.get("silent_soft_ratio", 1.01))
        or sil.get("longest_silence", 0) >= float(fcfg.get("max_silent_span", 1e9))
    ):
        # mostly quiet: a reaction channel needs the streamer audible for most of the clip
        reject.append(f"mostly silent (silent {sil['silent_ratio']:.0%}, longest gap {sil.get('longest_silence')}s)")
        sil["silent"] = True
    elif sil.get("available"):
        sil["silent"] = False

    model = yamnet_path or (cfg.get("models") or {}).get("yamnet")
    if model:
        mus = scan_music(path, model)
        details["music"] = mus
        if mus.get("available"):
            mr = mus["music_ratio"]
            if mr >= float(fcfg.get("music_ratio_reject", 0.35)):
                reject.append(f"music-heavy ({mr:.0%})")
            elif mus.get("segments"):
                flags.append(f"music spans {len(mus['segments'])} (ratio {mr:.0%})")

    vis = frame_screens(path)
    details["video"] = vis
    if vis.get("available"):
        if vis["dark_ratio"] >= float(fcfg.get("dark_ratio_reject", 0.60)):
            reject.append(f"too dark ({vis['dark_ratio']:.0%} of frames)")
        if vis["cutscene_ratio"] >= float(fcfg.get("cutscene_ratio_reject", 0.60)):
            reject.append(f"mostly cutscene/menu ({vis['cutscene_ratio']:.0%})")
        elif vis.get("menu_ratio", 0) >= float(fcfg.get("menu_ratio_reject", 0.75)):
            reject.append(f"static menu-like frames ({vis['menu_ratio']:.0%})")
        elif (vis.get("static_ratio", 0) >= float(fcfg.get("static_ratio_reject", 1.01))
              and vis.get("motion", 99) < float(fcfg.get("low_motion", 0))):
            reject.append(f"static screen / map or menu (static {vis['static_ratio']:.0%}, motion {vis.get('motion')})")
        elif vis["cutscene_ratio"] >= 0.3:
            flags.append(f"cutscene-like frames {vis['cutscene_ratio']:.0%}")

    rcfg = fcfg.get("reaction") or {}
    if rcfg.get("enabled", False):
        rx = reaction_stats(path, silent_rms=float(rcfg.get("tail_silent_rms", 0.015)))
        details["reaction"] = rx
        if rx.get("available"):
            if rx["spike_ratio"] < float(rcfg.get("min_spike_ratio", 1.5)):
                reject.append(f"no reaction spike (peak/median {rx['spike_ratio']})")
            tail_static = vis.get("tail_static_ratio", 0.0) if vis.get("available") else 0.0
            if (rx["tail_silent_ratio"] >= float(rcfg.get("tail_silent_ratio", 0.85))
                    and tail_static >= float(rcfg.get("tail_static_ratio", 0.8))):
                reject.append(f"dead ending (last ~6s silent {rx['tail_silent_ratio']:.0%}, static {tail_static:.0%})")

    nsfw = nsfw_scan(path, fps=float(fcfg.get("nsfw_fps", 0.5)), score=float(fcfg.get("nsfw_score", 0.45)))
    details["nsfw"] = nsfw
    if nsfw.get("available"):
        exp, sug = nsfw["exposed_ratio"], nsfw["suggestive_ratio"]
        if exp >= float(fcfg.get("nsfw_exposed_reject", 0.50)):
            reject.append(f"mostly explicit (exposed {exp:.0%})")
        elif exp > 0 or sug >= 0.1:
            flags.append(f"possible nudity (exposed {exp:.0%}, suggestive {sug:.0%})")

    return {"ok": not reject, "reject": reject, "flags": flags, "details": details}
