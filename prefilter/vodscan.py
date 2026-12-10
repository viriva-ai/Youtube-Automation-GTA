"""VOD chat-spike scan: find GTA moments in permitted channels' recent Twitch VODs that nobody has clipped yet.

Runs on the GitHub runner only (no Grok Bot time). For each recent archive of a permitted channel:
  chapters -> GTA 6 time ranges -> chat replay sampled every `step` seconds (public GQL) -> message rate and hype
  tokens per window -> peaks well above the rolling median -> skip peaks already covered by an existing Twitch clip
  -> candidate moment [onset - lead, onset + tail] of the VOD. The caller cuts that slice from the VOD and sends it
  through the same media screens, pre-roll, dedupe, transcript and prep package as a normal clip.
State (state/vod_scans.json) remembers how far each VOD was scanned and which peaks were tried.
"""
from __future__ import annotations
import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import gql
from .channels import twitch_login
from .discover import is_gta

log = logging.getLogger("prefilter.vodscan")

DEFAULTS = {
    "enabled": True,
    "state_file": "state/vod_scans.json",
    "vod_days": 4,              # only archives created in the last N days
    "vods_per_channel": 4,
    "max_vods_per_pass": 3,     # VOD ranges scanned per pass (time budget below also applies)
    "max_scan_seconds": 240,    # wall-clock budget for chat sampling per pass
    "max_range_hours": 6,       # cap per VOD per pass (resumes next pass)
    "step": 15,                 # chat sample spacing (s)
    "workers": 8,
    "min_ratio": 2.3,           # peak score / rolling median
    "min_rate": 0.8,            # messages per second at the peak
    "baseline_seconds": 600,
    "min_gap": 120,             # seconds between two peaks of one VOD
    "peaks_per_range": 6,
    "clip_seconds": 32,         # length of the cut moment (pre-roll is added later)
    "lead": 24,                 # seconds before the chat onset (chat reacts after the moment)
    "existing_clip_window": 45, # skip a peak within +-N s of an existing Twitch clip of the same VOD
    "retention_days": 10,
    "max_candidates_per_pass": 8,
}

HYPE_RE = re.compile(
    r"(lmao|lmfao|lol|kekw|omegalul|icant|lul|💀|😂|🤣|\?\?\?|no way|wtf|holy|clip|omg|w+\b|bro+|"
    r"jaja|jsjs|xd+|kkkk|ptm|madre|dios)", re.I)


def settings(cfg: dict) -> dict:
    s = dict(DEFAULTS)
    s.update(cfg.get("vodscan") or {})
    return s


def load_state(path: Path) -> dict:
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return d.get("vods") if isinstance(d, dict) and isinstance(d.get("vods"), dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_state(path: Path, vods: dict, retention_days: float) -> None:
    cutoff = time.time() - retention_days * 86400
    vods = {k: v for k, v in vods.items() if float(v.get("at") or 0) >= cutoff}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({"updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                      "vods": vods}, indent=1) + "\n", encoding="utf-8")


def gta_ranges(vod: dict, names=None) -> list[tuple[float, float]]:
    """GTA 6 time ranges of a VOD from its chapters (or the whole VOD when it has no chapters and its game is GTA)."""
    def gta(name: str) -> bool:
        return is_gta(name) or any(n.lower() == (name or "").lower() for n in (names or []))
    out = []
    if vod.get("chapters"):
        for start, dur, desc in vod["chapters"]:
            if gta(desc):
                end = start + dur if dur > 0 else vod.get("length") or start
                out.append((float(start), float(end)))
    elif gta(vod.get("game") or ""):
        out.append((0.0, float(vod.get("length") or 0)))
    return [(a, b) for a, b in out if b - a >= 120]


def sample_chat(vod_id: str, offsets: list[float], step: float, workers: int, fetch=None) -> dict[float, tuple[float, float]]:
    """offset -> (messages per second, hype share) for the window [offset, offset + step)."""
    fetch = fetch or gql.chat_window

    def one(o):
        msgs = fetch(vod_id, o)
        if msgs is None:
            return o, None
        inwin = [(t, m) for t, m in msgs if o <= t < o + step]
        if msgs and len(inwin) == len(msgs) and msgs[-1][0] < o + step:
            # the page filled up inside the window: rate = page size over the time it covered
            span = max(1.0, msgs[-1][0] - o + 1)
            rate = len(msgs) / span
        else:
            rate = len(inwin) / step
        hype = (sum(1 for _, m in inwin if HYPE_RE.search(m or "")) / len(inwin)) if inwin else 0.0
        return o, (rate, hype)

    out = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for o, v in ex.map(one, offsets):
            if v is not None:
                out[o] = v
    return out


def find_peaks(series: dict[float, tuple[float, float]], s: dict) -> list[dict]:
    if len(series) < 8:
        return []
    ts = np.array(sorted(series))
    rate = np.array([series[t][0] for t in ts])
    hype = np.array([series[t][1] for t in ts])
    score = rate * (1.0 + hype)
    step = float(s["step"])
    half = max(3, int(float(s["baseline_seconds"]) / step / 2))
    base = np.array([np.median(score[max(0, i - half): i + half + 1]) for i in range(len(score))])
    ratio = score / np.maximum(base, 0.05)
    order = np.argsort(-ratio)
    peaks, taken = [], []
    for i in order:
        if ratio[i] < float(s["min_ratio"]) or rate[i] < float(s["min_rate"]):
            break
        t = float(ts[i])
        if any(abs(t - x) < float(s["min_gap"]) for x in taken):
            continue
        # onset: earliest sample before the peak (<= 45 s back) already above 1.6x baseline
        j = i
        while j > 0 and ts[i] - ts[j - 1] <= 45 and ratio[j - 1] >= 1.6:
            j -= 1
        taken.append(t)
        peaks.append({"peak": t, "onset": float(ts[j]), "ratio": round(float(ratio[i]), 2),
                      "rate": round(float(rate[i]), 2), "hype": round(float(hype[i]), 2)})
        if len(peaks) >= int(s["peaks_per_range"]):
            break
    return peaks


def covered(t0: float, t1: float, vod_id: str, clips: list[dict], window: float) -> bool:
    for c in clips:
        if str(c.get("vod_id") or "") != str(vod_id) or c.get("vod_offset") is None:
            continue
        off = float(c["vod_offset"])
        if t0 - window <= off <= t1 + window:
            return True
    return False


def scan(cfg: dict, channels: list[dict], known_clips: list[dict], *, now: float | None = None,
         update_state: bool = True, vods_fn=None, chat_fn=None) -> tuple[list[dict], dict]:
    """-> (candidates, notes). Candidates are kind=vod_spike dicts with vod_id/vod_offset/clip window."""
    s = settings(cfg)
    notes = {"vods_checked": 0, "ranges_scanned": 0, "samples": 0, "peaks": 0, "covered_by_clip": 0}
    if not s["enabled"]:
        return [], {"skipped": "disabled"}
    now = now or time.time()
    spath = Path(cfg["_base_dir"]) / s["state_file"]
    state = load_state(spath)
    names = (cfg.get("deepsearch") or {}).get("gta_game_names") or []
    vods_fn = vods_fn or gql.user_vods
    t_start = time.time()
    todo = []
    seen_logins = set()
    for ch in channels:
        login = twitch_login(ch)
        if not login or login in seen_logins:
            continue
        seen_logins.add(login)
        try:
            vods = vods_fn(login, int(s["vods_per_channel"]))
        except Exception as e:
            log.info("vod list failed for %s: %s", login, e)
            continue
        for v in vods:
            notes["vods_checked"] += 1
            if v.get("created") and now - float(v["created"]) > float(s["vod_days"]) * 86400:
                continue
            st = state.get(v["id"]) or {}
            for a, b in gta_ranges(v, names):
                done_to = float(st.get("scanned_to") or 0)
                a2 = max(a, done_to)
                if b - a2 < 120:
                    continue
                todo.append((ch, v, a2, b))
    # newest VODs first, live/recording ones too (they grow; state resumes them)
    todo.sort(key=lambda x: -(x[1].get("created") or 0))
    cands = []
    for ch, v, a, b in todo[: int(s["max_vods_per_pass"])]:
        if time.time() - t_start > float(s["max_scan_seconds"]):
            break
        b = min(b, a + float(s["max_range_hours"]) * 3600)
        step = float(s["step"])
        offs = list(np.arange(a, b - step, step))
        series = sample_chat(v["id"], [float(o) for o in offs], step, int(s["workers"]), chat_fn)
        notes["ranges_scanned"] += 1
        notes["samples"] += len(series)
        if len(series) < 0.5 * max(1, len(offs)):
            log.info("vod %s: chat replay mostly unavailable (%d/%d)", v["id"], len(series), len(offs))
            continue
        st = state.setdefault(v["id"], {"channel": ch["name"], "tried": []})
        # leave the last few minutes of a recording VOD for the next pass (chat may still be arriving)
        st["scanned_to"] = round(b - (300 if v.get("recording") else 0), 1)
        st["at"] = round(time.time(), 1)
        for p in find_peaks(series, s):
            notes["peaks"] += 1
            t0 = max(0.0, p["onset"] - float(s["lead"]))
            t1 = t0 + float(s["clip_seconds"])
            if covered(t0, t1, v["id"], known_clips, float(s["existing_clip_window"])):
                notes["covered_by_clip"] += 1
                continue
            if any(abs(float(x) - t0) < 90 for x in st.get("tried") or []):
                continue
            st.setdefault("tried", []).append(round(t0, 1))
            hh, rem = divmod(int(t0), 3600)
            mm, ss = divmod(rem, 60)
            cands.append({
                "kind": "vod_spike", "platform": "twitch", "channel": ch["name"],
                "slug": f"vod{v['id']}-{int(t0)}", "clip_id": f"vod{v['id']}-{int(t0)}",
                "url": f"https://www.twitch.tv/videos/{v['id']}?t={hh}h{mm}m{ss}s",
                "title": "", "vod_title": v.get("title") or "", "game": "Grand Theft Auto VI",
                "vod_id": v["id"], "clip_start": round(t0, 2), "duration": float(s["clip_seconds"]),
                "vod_offset": round(t1, 2),      # clip END (pre-roll alignment tries offset-as-end first)
                "timestamp": (v.get("created") or now) + t0,
                "chat": p, "_hydrated": True, "views": None,
            })
    cands.sort(key=lambda c: -c["chat"]["ratio"] * (1 + c["chat"]["hype"]))
    cands = cands[: int(s["max_candidates_per_pass"])]
    notes["candidates"] = len(cands)
    notes["seconds"] = round(time.time() - t_start, 1)
    if update_state:
        save_state(spath, state, float(s["retention_days"]))
    return cands, notes


def cut_moment(c: dict, dest: Path) -> Path:
    """Download just the HLS segments covering the moment and trim it exactly (re-encoded, 720p cap)."""
    import subprocess
    from .preroll import vod_playlist, parse_playlist, pick_segments, _http_get
    start, dur = float(c["clip_start"]), float(c["duration"])
    url, headers, text = vod_playlist(str(c["vod_id"]))
    init, segs = parse_playlist(text, url)
    chosen = pick_segments(segs, start, start + dur)
    if not chosen or len(chosen) > 14:
        raise RuntimeError(f"unexpected segment span ({len(chosen)})")
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    raw = dest.with_suffix(".raw")
    with raw.open("wb") as f:
        if init:
            f.write(_http_get(init, headers))
        for _, _, u in chosen:
            f.write(_http_get(u, headers))
    rel = max(0.0, start - chosen[0][0])
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-ss", f"{rel:.3f}", "-t", f"{dur:.3f}",
                    "-i", str(raw), "-vf", "scale=-2:'min(720,ih)'", "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "18", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(dest)],
                   check=True, timeout=300)
    raw.unlink(missing_ok=True)
    return dest
