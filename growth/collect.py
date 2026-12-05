"""Network collection (public data only). Every function degrades to an empty result on failure."""
from __future__ import annotations
import base64
import json
import logging
import os
import re
import subprocess
import sys
import time
import urllib.parse
from datetime import datetime, timedelta, timezone

import requests

from . import parse

log = logging.getLogger("growth")
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
HANDLE = "HypeCuts-j4v"

# search-filter protobuf: sort 1=relevance 2=upload date 3=view count; date 1=hour 2=today 3=week 4=month; type 1=video; duration 1=<4 min
def sp_param(sort: int | None = None, date: int | None = None, typ: int = 1, dur: int | None = 1) -> str:
    inner = b""
    if date:
        inner += bytes([0x08, date])
    if typ:
        inner += bytes([0x10, typ])
    if dur:
        inner += bytes([0x18, dur])
    out = bytes([0x08, sort]) if sort else b""
    out += bytes([0x12, len(inner)]) + inner
    return urllib.parse.quote(base64.urlsafe_b64encode(out).decode())


SEARCHES = [
    # (query, sort, date) - several angles so one ranking quirk cannot dominate
    ("GTA 6 #shorts", 3, 3), ("GTA 6 #shorts", 3, 2), ("GTA 6 #shorts", 2, 2),
    ("GTA 6 funny moments shorts", 3, 3), ("GTA 6 streamer reaction shorts", 3, 3),
    ("GTA 6 clips shorts", 2, 3), ("GTA 6 gameplay shorts", 3, 2), ("GTA 6 shorts", 3, 4),
]


def http_get(url: str, tries: int = 2) -> str:
    for i in range(tries):
        try:
            r = requests.get(url, timeout=30, headers={"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"},
                             cookies={"CONSENT": "YES+1", "SOCS": "CAI"})
            if r.status_code == 200:
                return r.text
            log.warning("GET %s -> %s", url[:80], r.status_code)
        except requests.RequestException as e:
            log.warning("GET failed (%s)", type(e).__name__)
        time.sleep(2 + 2 * i)
    return ""


def search_market(searches=SEARCHES) -> list[dict]:
    seen, out = {}, []
    for q, sort, date in searches:
        url = "https://www.youtube.com/results?search_query=" + urllib.parse.quote_plus(q) + "&sp=" + sp_param(sort, date)
        rows = parse.parse_search_html(http_get(url))
        log.info("search %r sort=%s date=%s -> %d rows", q, sort, date, len(rows))
        for r in rows:
            if r["id"] not in seen:
                seen[r["id"]] = r
                out.append(r)
        time.sleep(1.0)
    return out


def ytdlp_json(url: str, flat: bool = False, timeout: int = 120) -> dict | None:
    cmd = [sys.executable, "-m", "yt_dlp", "-J", "--no-warnings", "--skip-download"]
    if flat:
        cmd.append("--flat-playlist")
    try:
        p = subprocess.run(cmd + [url], capture_output=True, text=True, timeout=timeout)
        if not p.stdout.strip():
            log.warning("yt-dlp returned nothing for %s: %s", url, (p.stderr or "").strip()[-160:])
            return None
        return json.loads(p.stdout)
    except (subprocess.TimeoutExpired, ValueError, OSError) as e:
        log.warning("yt-dlp failed for %s (%s)", url, type(e).__name__)
        return None


def own_channel(handle: str = HANDLE, max_videos: int = 60) -> dict:
    """Public channel numbers via yt-dlp: Shorts list (flat) + per-video details (views, duration, upload date, subs)."""
    out = {"handle": "@" + handle, "channel_id": None, "subscribers": None, "subscribers_source": None, "videos": []}
    flat = ytdlp_json(f"https://www.youtube.com/@{handle}/shorts", flat=True)
    if not flat:
        return out
    out["channel_id"] = flat.get("channel_id")
    subs = [flat.get("channel_follower_count")]
    for e in (flat.get("entries") or [])[:max_videos]:
        d = ytdlp_json(f"https://www.youtube.com/shorts/{e['id']}", timeout=60) or {}
        subs.append(d.get("channel_follower_count"))
        out["videos"].append({
            "id": e["id"], "title": d.get("title") or e.get("title"), "views": d.get("view_count", e.get("view_count")),
            "likes": d.get("like_count"), "duration_s": d.get("duration"), "upload_date": d.get("upload_date"),
        })
    subs = [s for s in subs if isinstance(s, int)]
    if subs:
        out["subscribers"] = max(subs)
        out["subscribers_source"] = "yt-dlp public page"
    else:
        n = subscribers_from_page(handle)
        if n is not None:
            out["subscribers"], out["subscribers_source"] = n, "public channel page"
    out["video_fetch_failures"] = sum(1 for v in out["videos"] if v["upload_date"] is None)
    return out


def subscribers_from_page(handle: str) -> int | None:
    """Public channel page text such as '4 subscribers' or '1.2K subscribers'."""
    html = http_get(f"https://www.youtube.com/@{handle}")
    m = re.search(r'"label":"([\d.,]+\s*[KMB]?) subscribers?"', html) or re.search(r'([\d.,]+[KMB]?) subscribers?', html)
    return parse.parse_count(m.group(1)) if m else None


def api_get(path: str, key: str, **params) -> dict | None:
    params["key"] = key
    try:
        r = requests.get("https://www.googleapis.com/youtube/v3/" + path, params=params, timeout=30)
        if r.status_code == 200:
            return r.json()
        log.warning("YouTube API %s -> %s", path, r.status_code)   # never log params (key)
    except requests.RequestException as e:
        log.warning("YouTube API failed (%s)", type(e).__name__)
    return None


def _iso_duration(s: str) -> int | None:
    m = re.fullmatch(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", s or "")
    if not m:
        return None
    h, mi, se = (int(x or 0) for x in m.groups())
    return h * 3600 + mi * 60 + se


def api_enrich(channel: dict, market: list[dict], key: str, handle: str = HANDLE) -> dict:
    """Optional YT_API_KEY: exact subscriber count, channel totals and exact publish times (fixes hour-of-day)."""
    info = {"used": False}
    if not key:
        return info
    ch = api_get("channels", key, part="statistics", forHandle=handle)
    items = (ch or {}).get("items") or []
    if items:
        st = items[0].get("statistics", {})
        if st.get("subscriberCount") is not None:
            channel["subscribers"] = int(st["subscriberCount"])
            channel["subscribers_source"] = "YouTube Data API (rounded to 3 significant digits by YouTube)"
        channel["total_channel_views_api"] = int(st["viewCount"]) if st.get("viewCount") else None
        channel["video_count_api"] = int(st["videoCount"]) if st.get("videoCount") else None
        info["used"] = True
    ids = [v["id"] for v in market][:150]
    pub = {}
    for i in range(0, len(ids), 50):
        r = api_get("videos", key, part="snippet,statistics,contentDetails", id=",".join(ids[i:i + 50]))
        for it in (r or {}).get("items", []):
            pub[it["id"]] = it
    for v in market:
        it = pub.get(v["id"])
        if not it:
            continue
        v["est_publish_utc"] = it["snippet"]["publishedAt"]
        v["hour_precise"] = True
        v["duration_s"] = _iso_duration(it["contentDetails"].get("duration")) or v.get("duration_s")
        if it.get("statistics", {}).get("viewCount") is not None:
            v["views"] = int(it["statistics"]["viewCount"])
        dt = datetime.fromisoformat(it["snippet"]["publishedAt"].replace("Z", "+00:00"))
        v["age_hours"] = max(0.1, (datetime.now(timezone.utc) - dt).total_seconds() / 3600)
    info["used"] = info["used"] or bool(pub)
    info["videos_enriched"] = len(pub)
    return info


def env_key() -> str:
    return os.environ.get("YT_API_KEY", "").strip()
