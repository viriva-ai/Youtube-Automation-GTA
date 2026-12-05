"""Parsers for YouTube search-result pages (public HTML) and their text fields. Pure functions."""
from __future__ import annotations
import json
import re

_NUM_RE = re.compile(r"([\d.,]+)\s*([KMB])?", re.I)


def parse_count(text: str | None) -> int | None:
    """'390,773 views' -> 390773; '1.2M views' -> 1200000; 'No views' -> 0; None if unparseable."""
    if not text:
        return None
    t = text.strip().lower()
    if t.startswith("no "):
        return 0
    m = _NUM_RE.search(t.replace("\xa0", " "))
    if not m:
        return None
    raw = m.group(1).replace(",", "")
    try:
        val = float(raw)
    except ValueError:
        return None
    mult = {"k": 1e3, "m": 1e6, "b": 1e9}.get((m.group(2) or "").lower(), 1)
    return int(round(val * mult))


def parse_duration(text: str | None) -> int | None:
    """'0:15' -> 15; '1:02:03' -> 3723."""
    if not text or not re.fullmatch(r"\d+(?::\d{1,2}){1,2}", text.strip()):
        return None
    secs = 0
    for part in text.strip().split(":"):
        secs = secs * 60 + int(part)
    return secs


_UNIT_H = {"second": 1 / 3600, "sec": 1 / 3600, "minute": 1 / 60, "min": 1 / 60, "hour": 1, "h": 1, "hr": 1,
           "day": 24, "d": 24, "week": 168, "w": 168, "month": 24 * 30, "mo": 24 * 30, "year": 24 * 365, "y": 24 * 365}


def parse_age_hours(text: str | None) -> tuple[float | None, bool]:
    """'7h ago' -> (7, True); '3 days ago' -> (72, False). Second value says whether the hour is precise (<24 h old)."""
    if not text:
        return None, False
    m = re.search(r"(\d+)\s*(seconds?|secs?|minutes?|mins?|hours?|hrs?|h|days?|d|weeks?|w|months?|mo|years?|y)\b", text.lower())
    if not m:
        return None, False
    n, unit = int(m.group(1)), m.group(2)
    key = unit if unit in _UNIT_H else unit.rstrip("s")
    hours = n * _UNIT_H.get(key, 0)
    if not hours:
        return None, False
    return float(hours), hours < 24


def _find_all(obj, key):
    if isinstance(obj, dict):
        if key in obj:
            yield obj[key]
        for v in obj.values():
            yield from _find_all(v, key)
    elif isinstance(obj, list):
        for v in obj:
            yield from _find_all(v, key)


def _txt(node) -> str:
    if not node:
        return ""
    if "simpleText" in node:
        return node["simpleText"]
    return "".join(r.get("text", "") for r in node.get("runs", []))


def extract_initial_data(html: str) -> dict | None:
    m = re.search(r"var ytInitialData = (\{.*?\});</script>", html, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(1))
    except ValueError:
        return None


def parse_search_html(html: str) -> list[dict]:
    """videoRenderer rows -> [{id,title,channel,views,duration_s,age_hours,age_precise,live}]."""
    data = extract_initial_data(html)
    if not data:
        return []
    out = []
    for v in _find_all(data, "videoRenderer"):
        vid = v.get("videoId")
        if not vid:
            continue
        pub = _txt(v.get("publishedTimeText"))
        age_h, precise = parse_age_hours(pub)
        live = "streamed" in pub.lower() or "watching" in _txt(v.get("viewCountText")).lower() or bool(v.get("upcomingEventData"))
        out.append({
            "id": vid,
            "title": _txt(v.get("title")),
            "channel": _txt(v.get("ownerText")),
            "views": parse_count(_txt(v.get("viewCountText"))),
            "duration_s": parse_duration(_txt(v.get("lengthText"))),
            "age_hours": age_h,
            "age_precise": precise,
            "live": live,
        })
    return out
