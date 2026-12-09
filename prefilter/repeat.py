"""Smarter repeat check: same moment as a sent/posted clip even when the VOD offset is far apart.

Two cheap signals, both scoped to the same streamer and a 7-day history:
- clip title: the normalized Twitch clip title is (almost) the same, e.g. "VAR" vs "var" vs "POG VAR";
- transcript: the prep package's word transcript shares most of its distinctive words (Jaccard).
History = state/sent_moments.json (prefilter sends) + state/posted_moments.json (seeded from our upload log).
"""
from __future__ import annotations
import difflib
import json
import re
import time
import unicodedata
from pathlib import Path

DEFAULTS = {
    "enabled": True,
    "days": 7,
    "posted_file": "state/posted_moments.json",
    "title_ratio": 0.85,       # difflib ratio on normalized titles
    "title_min_chars": 3,
    "transcript_jaccard": 0.35,
    "transcript_min_tokens": 8,
}

_GENERIC = {
    # clip titles / captions that say nothing about the moment
    "clip", "clips", "lol", "lmao", "xd", "xdd", "www", "omg", "wtf", "gg", "pog", "twitch", "live",
    "gta", "gta6", "gtavi", "6", "vi", "shorts", "short", "the", "a", "el", "la", "los", "las", "de", "en",
}
_STOP = set("""
a al algo algunas algunos ante antes aqui asi aun aunque bien cada como con contra cual cuando de del desde donde
dos el ella ellas ellos en entre era eran eres es esa esas ese eso esos esta estaba estan estar este esto estos
estoy fue ha hace hacer hasta hay la las le les lo los mas me mi mis mucho muy nada ni no nos o os otra otro para
pero poco por porque pues que se sea ser si sin sobre solo son su sus tambien te tiene todo todos tu tus un una uno
unos y ya yo eh ah oh ok okay vale bueno pues
a an and are as at be but by for from he her him his i in is it its me my of on or our she so that the their them
they this to was we were what when where which who will with you your
gta gta6 gtavi six vi
""".split())


def settings(cfg: dict) -> dict:
    s = dict(DEFAULTS)
    s.update(cfg.get("repeat") or {})
    return s


def _strip_accents(t: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKD", t) if not unicodedata.combining(ch))


def norm_title(t: str) -> str:
    t = _strip_accents(str(t or "").lower())
    t = re.sub(r"#\w+", " ", t)
    t = re.sub(r"[^a-z0-9ñ ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def norm_channel(c: str) -> str:
    c = str(c or "").lower().strip()
    c = re.sub(r"_(yt|twitch)$", "", c)
    return c


def title_informative(t: str, min_chars: int = 3) -> bool:
    n = norm_title(t)
    if len(n.replace(" ", "")) < min_chars:
        return False
    toks = [w for w in n.split() if w not in _GENERIC]
    return bool(toks)


def title_similar(a: str, b: str, ratio: float = 0.85, min_chars: int = 3) -> bool:
    na, nb = norm_title(a), norm_title(b)
    if not title_informative(na, min_chars) or not title_informative(nb, min_chars):
        return False
    if na == nb:
        return True
    ta, tb = set(na.split()), set(nb.split())
    short, long_ = (ta, tb) if len(ta) <= len(tb) else (tb, ta)
    # "var" inside "pog var": the short title's words all appear in the other, and it is not generic
    if short and short <= long_ and all(w not in _GENERIC for w in short):
        return True
    return difflib.SequenceMatcher(None, na, nb).ratio() >= ratio


def keywords(text: str) -> set[str]:
    t = _strip_accents(str(text or "").lower())
    return {w for w in re.findall(r"[a-zñ]{4,}", t) if w not in _STOP}


def transcript_overlap(a, b) -> float:
    ka = set(a) if isinstance(a, (list, set, tuple)) else keywords(a)
    kb = set(b) if isinstance(b, (list, set, tuple)) else keywords(b)
    if not ka or not kb:
        return 0.0
    return len(ka & kb) / len(ka | kb)


def load_rows(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    rows = data.get("moments") if isinstance(data, dict) else data
    return [r for r in (rows or []) if isinstance(r, dict)]


def recent(rows: list[dict], days: float, now: float | None = None) -> list[dict]:
    cutoff = (now if now is not None else time.time()) - days * 86400
    return [r for r in rows if float(r.get("at") or 0) >= cutoff]


def find_title_repeat(history: list[dict], cand: dict, rcfg: dict) -> dict | None:
    ch = norm_channel(cand.get("channel"))
    title = cand.get("title") or ""
    for r in history:
        if norm_channel(r.get("channel")) != ch:
            continue
        for rt in [r.get("title")] + list(r.get("alt_titles") or []):
            if rt and title_similar(title, rt, float(rcfg["title_ratio"]), int(rcfg["title_min_chars"])):
                return r
    return None


def find_transcript_repeat(history: list[dict], cand: dict, words, rcfg: dict) -> tuple[dict | None, float]:
    ch = norm_channel(cand.get("channel"))
    kw = keywords(words) if isinstance(words, str) else set(words or [])
    if len(kw) < int(rcfg["transcript_min_tokens"]):
        return None, 0.0
    best, best_score = None, 0.0
    for r in history:
        if norm_channel(r.get("channel")) != ch or not r.get("keywords"):
            continue
        rk = set(r["keywords"])
        if len(rk) < int(rcfg["transcript_min_tokens"]):
            continue
        score = transcript_overlap(kw, rk)
        if score > best_score:
            best, best_score = r, score
    if best and best_score >= float(rcfg["transcript_jaccard"]):
        return best, round(best_score, 3)
    return None, round(best_score, 3)


def read_transcript(pkg_dir: str | Path) -> str:
    p = Path(pkg_dir) / "transcript.json"
    if not p.exists():
        return ""
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ""
    if isinstance(data, dict):
        if data.get("text"):
            return str(data["text"])
        words = data.get("words") or []
        segs = data.get("segments") or []
        if words:
            return " ".join(str(w.get("word") if isinstance(w, dict) else w) for w in words)
        if segs:
            return " ".join(str(s.get("text") or "") for s in segs if isinstance(s, dict))
    return ""
