"""Deterministic narration prep (no model judgement): everything the box needs to place a voiceover on a clip.

Written next to the other package files as prep.json (all times in SOURCE seconds of the package's source.mp4,
i.e. including the pre-roll):

{
 "version": 1, "duration": 41.3, "preroll_seconds": 14.2,
 "suggested": {"setup_start", "payoff_start", "payoff_peak", "reaction_end", "basis": {...}},
 "speech_gaps":  [{"start","end","dur","speech_free","max_db","avg_db","quiet"}...],   # >= min_gap s without words
 "narration": {"intro": [{"start","end","score"}...], "outro_after": <s>},              # best windows, best first
 "lines": [{"start","end","text","words":n}...],            # transcript grouped into spoken lines (pause >= line_gap)
 "words": [{"start","end","text"}...],                      # word timings (same as transcript.json)
 "loudness": {"integrated_lufs","lra","true_peak_dbfs","speech_ratio","words_per_minute","median_db","peak_db"}
}

Pure functions on (words, energy curve, duration) so they are unit-testable without audio; `build_prep` does the I/O.
"""
from __future__ import annotations
import json
import logging
import re
import subprocess
from pathlib import Path

import numpy as np

log = logging.getLogger("prefilter.narration")

DEFAULTS = {"hop": 0.1, "min_gap": 0.8, "line_gap": 0.7, "quiet_db_below_median": 6.0,
            "setup_back": 8.0, "setup_min": 3.0, "payoff_back_ratio": 0.5, "reaction_ratio": 0.35,
            "reaction_max": 9.0, "intro_min": 1.6, "max_windows": 4}
EXCLAIM = re.compile(r"(no+\b|wha+t|wtf|oh my|holy|bro+\b|yo+\b|no way|let'?s go|ahh+|god|crazy|insane|!)", re.I)


def settings(cfg: dict | None) -> dict:
    s = dict(DEFAULTS)
    s.update(((cfg or {}).get("prep") or {}).get("narration") or {})
    return s


# ---------------------------------------------------------------- audio
def energy_db(x: np.ndarray, sr: int = 16000, hop: float = 0.1) -> list[float]:
    """RMS in dBFS per `hop` seconds."""
    h = int(sr * hop)
    n = len(x) // h
    if n < 1:
        return []
    r = np.sqrt((x[: n * h].reshape(n, h) ** 2).mean(axis=1))
    return [round(float(20 * np.log10(max(v, 1e-5))), 1) for v in r]


def ebur128(path: Path) -> dict:
    """Integrated loudness / LRA / true peak via ffmpeg's ebur128 (no files written). {} on failure."""
    try:
        r = subprocess.run(["ffmpeg", "-nostdin", "-nostats", "-i", str(path), "-vn", "-af", "ebur128=peak=true",
                            "-f", "null", "-"], capture_output=True, text=True, timeout=120)
    except Exception as e:
        log.warning("ebur128 failed: %s", str(e)[:120])
        return {}
    tail = r.stderr.split("Summary:")[-1]

    def grab(label: str):
        m = re.search(rf"{label}:\s+(-?[\d.]+|-inf)", tail)
        try:
            return float(m.group(1)) if m else None
        except ValueError:
            return None
    out = {"integrated_lufs": grab("I"), "lra": grab("LRA"), "true_peak_dbfs": grab("Peak")}
    return {k: v for k, v in out.items() if v is not None}


# ---------------------------------------------------------------- transcript
def spoken_lines(words: list[dict], line_gap: float = 0.7) -> list[dict]:
    lines, cur = [], []
    for w in words:
        if cur and float(w["start"]) - float(cur[-1]["end"]) >= line_gap:
            lines.append(cur)
            cur = []
        cur.append(w)
    if cur:
        lines.append(cur)
    return [{"start": round(float(l[0]["start"]), 2), "end": round(float(l[-1]["end"]), 2),
             "text": " ".join(str(w["text"]) for w in l), "words": len(l)} for l in lines]


def speech_gaps(words: list[dict], duration: float, energy: list[float], hop: float, min_gap: float = 0.8,
                quiet_below_median: float = 6.0) -> list[dict]:
    """Windows with no spoken words (>= min_gap s). `quiet` = also at least `quiet_below_median` dB under the clip's
    median active loudness (nothing loud going on either, so a voiceover will not fight a shout or explosion)."""
    act = [v for v in energy if v > -50]
    med = float(np.median(act)) if act else -40.0
    edges, t = [], 0.0
    for w in sorted(words, key=lambda w: float(w["start"])):
        a, b = float(w["start"]), float(w["end"])
        if a - t >= min_gap:
            edges.append((t, a))
        t = max(t, b)
    if duration - t >= min_gap:
        edges.append((t, duration))
    out = []
    for a, b in edges:
        seg = energy[int(a / hop): max(int(a / hop) + 1, int(b / hop))] or [-80.0]
        out.append({"start": round(a, 2), "end": round(b, 2), "dur": round(b - a, 2), "speech_free": True,
                    "max_db": round(max(seg), 1), "avg_db": round(float(np.mean(seg)), 1),
                    "quiet": bool(max(seg) <= med - quiet_below_median)})
    return out


# ---------------------------------------------------------------- moment suggestion
def suggest_moment(words: list[dict], energy: list[float], hop: float, duration: float, preroll: float = 0.0,
                   chat_at: float | None = None, s: dict | None = None) -> dict:
    """Setup start / payoff / reaction end from the audio energy peak (clip part only), optional chat spike and the
    transcript. Heuristic and deterministic; the box still verifies it against its own analysis."""
    s = {**DEFAULTS, **(s or {})}
    if len(energy) < 8:
        return {}
    e = np.array(energy, dtype=float)
    lin = 10 ** (e / 20)
    sm = np.convolve(lin, np.ones(5) / 5, mode="same")                      # 0.5 s smoothing
    lo = int(max(0.0, preroll + 1.0) / hop)
    hi = len(sm)
    if chat_at is not None:                                                  # chat reacts a few seconds after the moment
        lo = max(lo, int(max(0.0, chat_at - 12.0) / hop))
        hi = min(hi, int((chat_at + 6.0) / hop) + 1)
    if hi - lo < 5:
        lo, hi = 0, len(sm)
    # exclaim words nudge the peak toward shouted lines
    bonus = np.zeros(len(sm))
    for w in words:
        if EXCLAIM.search(str(w["text"])):
            i = int(float(w["start"]) / hop)
            bonus[max(0, i - 2): i + 8] += 0.15 * float(sm.max())
    pk = lo + int(np.argmax((sm + bonus)[lo:hi]))
    peak_v = float(sm[pk])
    i = pk
    while i > lo and sm[i - 1] >= s["payoff_back_ratio"] * peak_v and (pk - i) * hop < 3.0:
        i -= 1
    payoff_start = i * hop
    j = pk
    limit = min(len(sm) - 1, pk + int(s["reaction_max"] / hop))
    last = pk
    for k in range(pk, limit + 1):
        if sm[k] >= s["reaction_ratio"] * peak_v:
            last = k
    reaction_end = min(duration, (last + 1) * hop + 0.5)
    # setup: start of the spoken line that begins 3-8 s before the payoff (a clean sentence start)
    lines = spoken_lines(words, s["line_gap"])
    target = payoff_start - s["setup_back"]
    cand = [l for l in lines if payoff_start - s["setup_back"] <= l["start"] <= payoff_start - s["setup_min"]]
    if cand:
        setup_start = cand[0]["start"]
        how = "line-start"
    else:
        prev = [l for l in lines if l["start"] < payoff_start - s["setup_min"]]
        setup_start = max(0.0, prev[-1]["start"]) if prev and payoff_start - prev[-1]["start"] <= s["setup_back"] + 4 else max(0.0, target + 2.0)
        how = "nearest-line" if prev else "fixed-offset"
    setup_start = max(0.0, min(setup_start, payoff_start - s["setup_min"]))
    return {"setup_start": round(setup_start, 2), "payoff_start": round(payoff_start, 2),
            "payoff_peak": round(pk * hop + hop / 2, 2), "reaction_end": round(reaction_end, 2),
            "basis": {"peak_db": round(float(20 * np.log10(max(peak_v, 1e-5))), 1), "setup": how,
                      "chat_at": chat_at, "exclaim_words": sum(1 for w in words if EXCLAIM.search(str(w["text"])))}}


def intro_windows(sug: dict, gaps: list[dict], words: list[dict], s: dict | None = None) -> list[dict]:
    """Candidate spans for the opening hook, inside the setup (before the payoff). Speech-free gaps first, then
    the quietest stretches; each span is where the voice may START and must END (`end`)."""
    s = {**DEFAULTS, **(s or {})}
    if not sug:
        return []
    a0, b0 = sug["setup_start"], max(sug["setup_start"], sug["payoff_start"] - 0.3)
    out = []
    for g in gaps:
        a, b = max(a0, g["start"]), min(b0, g["end"])
        if b - a >= s["intro_min"]:
            out.append({"start": round(a, 2), "end": round(b, 2), "speech_free": True,
                        "score": round((b - a) + (1.0 if g["quiet"] else 0.0) - 0.05 * (a - a0), 2)})
    if not out and b0 - a0 >= s["intro_min"]:
        # whole setup is talked over: offer it, scored by how little of it is speech
        talk = sum(max(0.0, min(float(w["end"]), b0) - max(float(w["start"]), a0)) for w in words)
        out.append({"start": round(a0, 2), "end": round(b0, 2), "speech_free": False,
                    "score": round(-talk / max(1e-6, b0 - a0), 2)})
    out.sort(key=lambda w: -w["score"])
    return out[: int(s["max_windows"])]


# ---------------------------------------------------------------- build
def build_prep(src: Path, tr: dict, metrics: dict, preroll: float, cfg: dict | None = None,
               chat: dict | None = None, kind: str | None = None) -> dict:
    """prep.json content for one package. Never raises: failures degrade to fewer fields."""
    s = settings(cfg)
    words = [{"start": float(w["start"]), "end": float(w["end"]), "text": str(w["text"])} for w in tr.get("words") or []]
    dur = float(metrics.get("duration") or 0.0)
    out: dict = {"version": 1, "duration": round(dur, 2), "preroll_seconds": round(float(preroll or 0.0), 2),
                 "words": words, "lines": spoken_lines(words, s["line_gap"])}
    try:
        from .media import load_audio_16k
        en = energy_db(load_audio_16k(src), 16000, s["hop"])
        act = [v for v in en if v > -50]
        loud = ebur128(src)
        total_speech = sum(w["end"] - w["start"] for w in words)
        loud.update({"median_db": round(float(np.median(act)), 1) if act else None,
                     "peak_db": round(max(en), 1) if en else None,
                     "speech_ratio": round(total_speech / dur, 3) if dur else None,
                     "words_per_minute": round(len(words) / (dur / 60.0), 1) if dur else None})
        out["loudness"] = loud
        out["energy_hop"] = s["hop"]
        out["speech_gaps"] = speech_gaps(words, dur, en, s["hop"], s["min_gap"], s["quiet_db_below_median"])
        chat_at = None
        if chat and kind == "vod_spike":
            lead = float(((cfg or {}).get("vodscan") or {}).get("lead", 24.0))
            chat_at = float(preroll or 0.0) + lead
        sug = suggest_moment(words, en, s["hop"], dur, float(preroll or 0.0), chat_at, s)
        out["suggested"] = sug
        out["narration"] = {"intro": intro_windows(sug, out["speech_gaps"], words, s),
                            "outro_after": sug.get("reaction_end") if sug else None}
    except Exception as e:                                   # never block a package on a narration-prep problem
        log.warning("narration prep degraded: %s", str(e)[:200])
        out["error"] = str(e)[:200]
    return out
