"""Cheap GitHub-side quality checks and the energy ("crazy") score used to rank the ready queue.

- transcript_problems: garbled / hallucinated transcripts (wrong language for the streamer, low word confidence,
  looped repetition) and clips with barely any speech.
- visual hashes: 64-bit dHash per sampled frame; two moments of one streamer that share many near-identical frames
  are the same location/activity (e.g. the same rooftop basketball bit clipped twice).
- energy_score: 0..1 from loudness spikes, burstiness, speech density, motion, chat spike / view velocity and hype words.
"""
from __future__ import annotations
import math
import re
from collections import Counter

import numpy as np

QDEFAULTS = {
    "enabled": True,
    "default_languages": ["en"],
    "min_words_per_second": 0.35,     # below this the clip has barely any talking (judged on the clip part)
    "min_avg_word_prob": 0.40,        # faster-whisper mean word probability; hallucinations sit far below
    "wrong_language_max_prob": 0.80,  # wrong language AND detector unsure (or low word prob) -> garbled
    "repeat_top_share": 0.40,         # one token is >40% of all tokens (looped hallucination)
    "repeat_min_tokens": 12,
    "visual_repeat": True,
    "visual_hamming": 12,
    "visual_match_ratio": 0.30,
    "visual_days": 7,
    "min_energy": 0.12,               # drop clearly flat clips (score below this) before prep
}

HYPE_WORDS = [
    "oh my god", "omg", "what", "no way", "bro", "yo", "holy", "let's go", "lets go", "run", "wtf", "dude",
    "crazy", "insane", "nah", "what the", "oh no", "help", "stop", "go go", "dead", "jesus",
    # es / pt
    "no puede ser", "madre mía", "madre mia", "dios", "hostia", "vamos", "qué", "que pasa", "corre", "joder",
    "meu deus", "caralho", "nossa", "corre",
]


def qsettings(cfg: dict) -> dict:
    s = dict(QDEFAULTS)
    s.update(cfg.get("quality") or {})
    return s


def channel_languages(ch: dict | None, q: dict) -> list[str]:
    langs = (ch or {}).get("languages") or q.get("default_languages") or ["en"]
    return [str(l).lower()[:2] for l in langs]


def transcript_problems(tr: dict, clip_seconds: float, langs: list[str], q: dict) -> list[str]:
    """Reasons to reject a transcript (empty list = fine)."""
    out = []
    words = tr.get("words") or []
    toks = [re.sub(r"[^\w']+", "", str(w.get("text") or "")).lower() for w in words]
    toks = [t for t in toks if t]
    n = len(toks)
    secs = max(1.0, float(clip_seconds or 0))
    wps = n / secs
    lang = str(tr.get("language") or "").lower()[:2]
    lp = tr.get("language_probability")
    awp = tr.get("avg_word_prob")
    if wps < float(q["min_words_per_second"]):
        out.append(f"barely any speech ({n} words in {secs:.0f}s)")
    if awp is not None and n >= 5 and float(awp) < float(q["min_avg_word_prob"]):
        out.append(f"garbled transcript (word confidence {float(awp):.2f})")
    if lang and langs and lang not in langs and n >= 3:
        unsure = lp is None or float(lp) < float(q["wrong_language_max_prob"])
        weak = awp is not None and float(awp) < 0.6
        if unsure or weak:
            out.append(f"transcript language '{lang}' is not the streamer's ({'/'.join(langs)}), likely hallucinated")
    if n >= int(q["repeat_min_tokens"]):
        top, cnt = Counter(toks).most_common(1)[0]
        if cnt / n > float(q["repeat_top_share"]):
            out.append(f"looped transcript ('{top}' is {cnt}/{n} words)")
    return out


def hype_word_score(text: str) -> float:
    low = f" {str(text or '').lower()} "
    hits = sum(low.count(f" {w}") for w in HYPE_WORDS)
    return min(1.0, hits / 6.0)


# ---------------------------------------------------------------- visual repeat
def dhash_frames(frames: np.ndarray, n: int = 8, every: int = 1, limit: int = 30) -> list[str]:
    import cv2
    out = []
    for fr in frames[::max(1, every)][:limit]:
        g = cv2.cvtColor(np.ascontiguousarray(fr), cv2.COLOR_BGR2GRAY)
        sm = cv2.resize(g, (n + 1, n), interpolation=cv2.INTER_AREA).astype(np.int16)
        bits = (sm[:, 1:] > sm[:, :-1]).flatten()
        out.append(f"{int(''.join('1' if b else '0' for b in bits), 2):016x}")
    return out


def visual_match(a: list[str], b: list[str], hamming: int = 12) -> float:
    """Share of a's frames with a near-identical frame in b."""
    if not a or not b:
        return 0.0
    bi = [int(x, 16) for x in b]
    hit = 0
    for x in a:
        xi = int(x, 16)
        if min(bin(xi ^ y).count("1") for y in bi) <= hamming:
            hit += 1
    return hit / len(a)


def find_visual_repeat(history: list[dict], channel: str, hashes: list[str], q: dict) -> tuple[dict | None, float]:
    from .repeat import norm_channel
    ch = norm_channel(channel)
    best, score = None, 0.0
    for r in history:
        if norm_channel(r.get("channel")) != ch or not r.get("vhash"):
            continue
        m = visual_match(hashes, r["vhash"], int(q["visual_hamming"]))
        if m > score:
            best, score = r, m
    if best is not None and score >= float(q["visual_match_ratio"]):
        return best, round(score, 2)
    return None, round(score, 2)


# ---------------------------------------------------------------- energy
def _clip01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def energy_score(details: dict, *, words: int | None = None, clip_seconds: float | None = None,
                 transcript: str = "", chat: dict | None = None, views: float | None = None,
                 age_hours: float | None = None) -> dict:
    """-> {"energy": 0..1, "parts": {...}}. Inputs come from media.apply_filters details (+ transcript, chat)."""
    rx = details.get("reaction") or {}
    sil = details.get("silence") or {}
    vis = details.get("video") or {}
    spike = float(rx.get("spike_ratio") or 0)
    parts = {
        "spike": _clip01(math.log(max(spike, 1.0)) / math.log(10.0)),
        "burst": _clip01(float(rx.get("burst_ratio") or 0) / 0.25),
        "loud": _clip01((float(rx.get("peak_rms") or 0) - 0.05) / 0.25),
        "motion": _clip01((float(vis.get("motion") or 0) - 4.0) / 20.0),
        "talk": _clip01(((words or 0) / max(1.0, clip_seconds or 30)) / 2.5) if words is not None else 0.4,
        "hype_words": hype_word_score(transcript),
    }
    if chat:
        parts["crowd"] = _clip01((float(chat.get("ratio") or 0) - 1.5) / 3.0) * (0.7 + 0.3 * float(chat.get("hype") or 0))
    elif views is not None:
        vel = float(views or 0) / max(0.5, float(age_hours or 24))
        parts["crowd"] = _clip01(math.sqrt(max(vel, 0)) / math.sqrt(1500))
    else:
        parts["crowd"] = 0.3
    # crowd (chat spike / view velocity) is the human "this was crazy" signal; motion alone is just driving
    w = {"spike": 0.20, "burst": 0.12, "loud": 0.08, "motion": 0.06, "talk": 0.12, "hype_words": 0.10, "crowd": 0.32}
    e = sum(parts[k] * w[k] for k in w)
    pen = 0.0
    pen += 0.25 * _clip01((float(sil.get("silent_ratio") or 0) - 0.25) / 0.5)
    pen += 0.15 * _clip01((float(vis.get("static_ratio") or 0) - 0.5) / 0.5)
    pen += 0.10 * _clip01((float(vis.get("cutscene_ratio") or 0) - 0.4) / 0.6)
    e = _clip01(e - pen)
    return {"energy": round(e, 3), "parts": {k: round(v, 2) for k, v in parts.items()}, "penalty": round(pen, 3)}
