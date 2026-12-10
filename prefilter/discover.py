"""yt-dlp candidate discovery on permitted/tolerated channels. No API tokens."""
from __future__ import annotations
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from .channels import twitch_login

log = logging.getLogger("prefilter.discover")

GTA_RE = re.compile(
    r"\bgta\s*[-:]?\s*(6|vi|six|vice city)\b|\bgta6\b|\bgta\s*vi\b|"
    r"\bgrand theft auto\s*(vi|6|six|vice)?\b",
    re.I,
)
CUTSCENE_TITLE_RE = re.compile(
    r"\b(full\s+cutscene|story\s+cutscene|entire\s+cutscene|watch the (ending|story cutscene))\b", re.I,
)
NSFW_TITLE_RE = re.compile(r"\b(nsfw|nude|nudity|only\s*fans|porn)\b", re.I)
LEAKED_FOOTAGE_RE = re.compile(
    r"\b("
    r"leaked?\s+(the\s+)?(ending|finale|final\s+(mission|cutscene)|ending\s+cutscene|story)|"
    r"(the\s+)?(ending|finale|final\s+(mission|final\s+cutscene))\s+(was\s+)?leaked?|"
    r"(gta\s*(6|vi|six)\s+)?(ending|finale)\s+leak|"
    r"spoiler(s)?\s*(alert)?[:\s-]*(the\s+)?(ending|finale)|"
    r"unreleased\s+(ending|finale|final\s+cutscene)|"
    r"watch\s+(the\s+)?leaked\s+ending|"
    r"leak(ed)?\s+(footage|scene|cutscene|mission)"
    r")\b",
    re.I,
)
HYPE_KEYWORDS = [
    "crash", "crashed", "wreck", "explode", "exploded", "scream", "screaming", "insane", "crazy",
    "no way", "wtf", "holy", "clip it", "6 star", "6-star", "wanted", "prologue", "landing",
    "seaplane", "died", "dead", "fails", "fail", "rage", "crashout", "police", "cops", "heist",
    "lmao", "omg", "bro", "what", "impossible", "perfect", "unreal", "speechless", "jason", "mandy",
]


def is_gta(*parts) -> bool:
    blob = " ".join(str(p) for p in parts if p)
    return bool(GTA_RE.search(blob))


def clip_category(c: dict) -> str:
    """The clip's OWN Twitch category (yt-dlp `categories`), not the VOD's current game."""
    return str(c.get("game") or "").strip()


def non_gta_category(c: dict, s: dict | None = None) -> bool:
    """True when the clip's own category is known and is not GTA 6.

    Twitch stream titles often keep "GTA VI" while the streamer sits in Just Chatting, and a VOD's
    `video.game` is only its latest category, so neither proves the clip shows GTA.
    """
    if (s or {}).get("strict_clip_category", True) is False:
        return False
    if c.get("kind") not in ("clip", None):
        return False
    game = clip_category(c)
    return bool(game) and not is_gta(game)


def leaked_title(*parts) -> bool:
    blob = " ".join(str(p) for p in parts if p)
    return bool(LEAKED_FOOTAGE_RE.search(blob))


def clips_range_for(hours: float) -> str:
    if hours <= 24:
        return "24hr"
    if hours <= 7 * 24:
        return "7d"
    return "30d"


def ytdlp_flat(url: str, playlist_end: int = 40) -> list[dict]:
    from yt_dlp import YoutubeDL
    opts = {"quiet": True, "no_warnings": True, "extract_flat": "in_playlist", "skip_download": True,
            "playlistend": playlist_end, "ignoreerrors": True, "socket_timeout": 20, "retries": 2}
    with YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False) or {}
    if info.get("entries") is None and info.get("url"):
        return [info]
    return [e for e in (info.get("entries") or []) if e]


def ytdlp_info(url: str) -> dict:
    from yt_dlp import YoutubeDL
    opts = {"quiet": True, "no_warnings": True, "skip_download": True, "ignoreerrors": True,
            "socket_timeout": 20, "retries": 2}
    with YoutubeDL(opts) as ydl:
        return ydl.extract_info(url, download=False) or {}


def _ts_of(entry: dict) -> float | None:
    if entry.get("timestamp"):
        try:
            return float(entry["timestamp"])
        except (TypeError, ValueError):
            return None
    if entry.get("upload_date") and len(str(entry["upload_date"])) == 8:
        try:
            d = datetime.strptime(str(entry["upload_date"]), "%Y%m%d").replace(tzinfo=timezone.utc)
            return d.timestamp()
        except ValueError:
            return None
    return None


def _game_from(info: dict) -> str:
    cats = info.get("categories") or info.get("category") or info.get("game") or ""
    if isinstance(cats, list):
        return " ".join(str(c) for c in cats)
    return str(cats or "")


def _clip_url(entry: dict, login: str) -> str:
    url = entry.get("url") or entry.get("webpage_url") or ""
    if url:
        return url
    slug = entry.get("display_id") or entry.get("id")
    if slug and login:
        return f"https://www.twitch.tv/{login}/clip/{slug}"
    return ""


def is_clipper_reupload(info: dict, ch: dict) -> bool:
    extractor = (info.get("extractor") or info.get("extractor_key") or "").lower()
    btype = (info.get("broadcast_type") or info.get("_type") or "").lower()
    if "twitch" in extractor or "twitch" in (info.get("webpage_url") or ""):
        if btype in ("upload", "uploaded"):
            return True
        return False
    expected = [
        (ch.get("display_name") or ""),
        ch.get("name") or "",
        (ch.get("url") or ""),
        (ch.get("youtube_channel_id") or ""),
    ]
    blob = " ".join(str(x) for x in [
        info.get("channel"), info.get("uploader"), info.get("channel_id"), info.get("uploader_id"),
        info.get("channel_url"), info.get("uploader_url"), info.get("webpage_url"),
    ] if x).lower()
    for exp in expected:
        token = str(exp).strip().rstrip("/").split("/")[-1].lstrip("@").lower()
        if token and token in blob:
            return False
    return True


def slug_from_url(url: str) -> str:
    """Twitch clip slug (or YouTube id) from a clip/watch URL, ignoring numeric-only leftovers."""
    if not url:
        return ""
    url = url.split("?")[0].rstrip("/")
    if "/clip/" in url:
        slug = url.split("/clip/")[-1]
        return slug if slug and not slug.isdigit() else ""
    if "youtu.be/" in url:
        return url.split("youtu.be/")[-1]
    if "watch" in url and "v=" in (url.split("?")[-1] if "?" in url else ""):
        # handled via query; we stripped '?', so skip
        return ""
    return ""


def clip_slug(c: dict) -> str:
    from_url = slug_from_url(c.get("url") or "")
    raw = str(c.get("slug") or c.get("clip_id") or c.get("display_id") or c.get("id") or "").strip()
    # prefer the human Twitch slug over a numeric yt-dlp id
    if from_url:
        return from_url
    return raw


def duration_ok(c: dict, s: dict) -> bool:
    d = c.get("duration")
    if not d:
        return True
    if c.get("kind") in ("vod", "vod_spike"):
        return True
    return s["min_duration"] <= float(d) <= s["max_duration"] + 5


def passes_meta_filters(c: dict, ch: dict, s: dict) -> tuple[bool, str]:
    if c.get("clipper_reupload"):
        return False, "clipper re-upload"
    title = c.get("title") or ""
    if CUTSCENE_TITLE_RE.search(title):
        return False, "story cutscene title"
    if NSFW_TITLE_RE.search(title):
        return False, "nsfw title"
    if leaked_title(title, c.get("vod_title"), c.get("game")):
        return False, "leaked ending/footage title"
    if non_gta_category(c, s):
        return False, f"clip category is not GTA ({clip_category(c)})"
    views = c.get("views")
    if views is not None and int(views) < int(s.get("min_views") or 0):
        return False, f"views {views}"
    if c.get("kind") in ("vod",) and not is_gta(c.get("title"), c.get("game"), c.get("vod_title")):
        return False, "not GTA"
    if c.get("kind") in ("clip", "youtube", "live_queue") and not is_gta(
            c.get("title"), c.get("game"), c.get("vod_title"), c.get("stream_title")):
        if c.get("game") or c.get("_hydrated"):
            return False, "not GTA"
    if not duration_ok(c, s):
        return False, f"duration {c.get('duration')}"
    return True, "ok"


def require_gta_after_hydrate(c: dict) -> bool:
    if non_gta_category(c):
        return False
    if is_gta(c.get("title"), c.get("game"), c.get("vod_title"), c.get("stream_title")):
        return True
    if c.get("kind") == "vod_spike" and is_gta(c.get("vod_title"), c.get("game")):
        return True
    return False


def keyword_score(text: str) -> float:
    low = (text or "").lower()
    hits = sum(1 for k in HYPE_KEYWORDS if k in low)
    return min(hits / 3.0, 1.0)


def hype_score(c: dict, now: float | None = None) -> float:
    now = now or time.time()
    views = float(c.get("views") or 0)
    ts = c.get("timestamp")
    age_h = 24.0 if not ts else max(0.15, (now - float(ts)) / 3600.0)
    vel = views / age_h
    vel_n = min(1.0, (vel ** 0.5) / (800 ** 0.5)) if vel > 0 else 0.0
    kw = keyword_score(" ".join(filter(None, [c.get("title"), c.get("game"), c.get("vod_title")])))
    return round(0.55 * vel_n + 0.15 * float(c.get("audio_score") or 0) + 0.30 * kw, 4)


def boost_score(c: dict, keywords) -> float:
    kws = [str(k).strip().lower() for k in (keywords or []) if str(k).strip()]
    if not kws:
        return 0.0
    blob = " ".join(str(p) for p in (c.get("title"), c.get("vod_title"), c.get("stream_title")) if p).lower()
    hits = [k for k in kws if k in blob]
    if not hits:
        return 0.0
    return round(min(1.0, 0.9 + 0.1 * len(hits)), 4)


def rank_score(c: dict, s: dict, now: float | None = None) -> float:
    base = float(c.get("hype_score") if c.get("hype_score") is not None else hype_score(c, now))
    kws = s.get("boost_keywords") or []
    if not kws:
        return base
    return round(base + float(s.get("boost_weight", 0.6)) * boost_score(c, kws), 4)


def clip_vod_info(slug: str) -> dict | None:
    """VOD id + offset for a Twitch clip (public GQL via yt-dlp's own client). Best-effort -> None on any failure."""
    import re as _re
    slug = _re.sub(r"[^A-Za-z0-9_-]", "", slug or "")
    if not slug:
        return None
    try:
        import yt_dlp
        from yt_dlp.extractor.twitch import TwitchClipsIE
        ie = TwitchClipsIE(yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True}))
        q = ('query{clip(slug:"%s"){title durationSeconds videoOffsetSeconds game{name} '
             'video{id game{name}}}}') % slug
        clip = (((ie._download_base_gql(slug, {"query": q}, "vod offset") or {}).get("data") or {}).get("clip")) or {}
        vid = (clip.get("video") or {}).get("id")
        off = clip.get("videoOffsetSeconds")
        if not vid or off is None:
            return None
        return {"vod_id": str(vid), "vod_offset": float(off),
                "clip_game": ((clip.get("game") or {}).get("name") or ""),
                "vod_game": (((clip.get("video") or {}).get("game") or {}).get("name") or "")}
    except Exception as e:
        log.info("no VOD info for %s: %s", slug, str(e)[:120])
        return None


def fetch_twitch_clips_ytdlp(ch: dict, hours: float, playlist_end: int) -> list[dict]:
    login = twitch_login(ch)
    if not login:
        return []
    url = f"https://www.twitch.tv/{login}/clips?filter=clips&range={clips_range_for(hours)}"
    try:
        entries = ytdlp_flat(url, playlist_end)
    except Exception as e:
        log.warning("[%s] yt-dlp clips failed: %s", ch.get("name"), e)
        return []
    out = []
    for e in entries:
        out.append({
            "kind": "clip", "channel": ch["name"], "platform": "twitch",
            "title": e.get("title") or "",
            "url": _clip_url(e, login),
            "clip_id": e.get("display_id") or e.get("id"),
            "slug": e.get("display_id") or e.get("id"),
            "views": int(e.get("view_count") or 0),
            "timestamp": _ts_of(e),
            "duration": float(e.get("duration") or 0) or None,
            "game": _game_from(e),
        })
    return out


def fetch_youtube_short_videos(ch: dict, hours: float, playlist_end: int) -> list[dict]:
    """Recent videos on the streamer's own YouTube channel that already look like Shorts."""
    url = ch.get("url") or ""
    if (ch.get("platform") or "") != "youtube" or not url:
        return []
    list_url = url.rstrip("/") + "/videos"
    try:
        entries = ytdlp_flat(list_url, playlist_end)
    except Exception as e:
        log.warning("[%s] yt-dlp youtube failed: %s", ch.get("name"), e)
        return []
    since = time.time() - hours * 3600
    out = []
    for e in entries:
        ts = _ts_of(e)
        if ts and ts < since:
            continue
        dur = float(e.get("duration") or 0) or None
        out.append({
            "kind": "youtube", "channel": ch["name"], "platform": "youtube",
            "title": e.get("title") or "",
            "url": e.get("url") or e.get("webpage_url") or "",
            "clip_id": e.get("id"),
            "slug": e.get("id"),
            "views": int(e.get("view_count") or 0),
            "timestamp": ts,
            "duration": dur,
            "game": _game_from(e),
        })
    return out


def within_hours(c: dict, since: float) -> bool:
    ts = c.get("timestamp")
    if not ts:
        return True
    return float(ts) >= since


def hydrate_clip(c: dict, ch: dict) -> dict:
    if not c.get("url"):
        return c
    try:
        info = ytdlp_info(c["url"])
    except Exception as e:
        log.debug("hydrate failed %s: %s", c.get("url"), e)
        return c
    c = dict(c)
    c["title"] = c.get("title") or info.get("title") or ""
    c["duration"] = c.get("duration") or (float(info["duration"]) if info.get("duration") else None)
    c["views"] = c.get("views") or int(info.get("view_count") or 0)
    c["game"] = c.get("game") or _game_from(info)
    c["timestamp"] = c.get("timestamp") or _ts_of(info)
    c["clipper_reupload"] = is_clipper_reupload(info, ch)
    if info.get("display_id"):
        c["clip_id"] = info.get("display_id")
        c["slug"] = c.get("slug") or info.get("display_id")
    c["_hydrated"] = True
    return c


def fetch_twitch_clips_gql(ch: dict, hours: float, s: dict) -> list[dict] | None:
    """Deep GQL listing: fresh clips (LAST_DAY/LAST_WEEK) + the channel's most-viewed clips of the past month, each
    with its own category, VOD id and VOD offset. None when GQL is unavailable (caller falls back to yt-dlp)."""
    from . import gql
    login = twitch_login(ch)
    g = s.get("gql") or {}
    if not login or not g.get("enabled", True):
        return None
    fresh_period = "LAST_DAY" if hours <= 24 else "LAST_WEEK"
    fresh = gql.user_clips(login, fresh_period, int(g.get("fresh_pages", 2)))
    if fresh is None:
        return None
    seen = {c["slug"] for c in fresh}
    out = list(fresh)
    top = s.get("top_window") or {}
    if top.get("enabled"):
        days = float(top.get("days") or 7)
        period = "LAST_WEEK" if days <= 7 else "LAST_MONTH"
        for c in gql.user_clips(login, period, int(g.get("top_pages", 4))) or []:
            if c["slug"] in seen:
                continue
            seen.add(c["slug"])
            c["window"] = "top"
            out.append(c)
    for c in out:
        c["channel"] = ch["name"]
    return out


def category_scan(channels: list[dict], s: dict) -> list[dict]:
    """GTA 6 category clip directory (all of Twitch, most viewed) filtered to permitted channels.

    Catches permitted clips the per-channel listing missed. Also returns the non-permitted broadcasters it saw
    (for the permission-research report), under the "_others" key of the first element's notes.
    """
    from . import gql
    g = s.get("gql") or {}
    cs = g.get("category_scan") or {}
    if not g.get("enabled", True) or not cs.get("enabled", True):
        return []
    by_login = {}
    for ch in channels:
        lg = twitch_login(ch)
        if lg:
            by_login.setdefault(lg, ch)
    out = []
    for game in (cs.get("games") or ["Grand Theft Auto VI"]):
        for period, pages in (("LAST_DAY", int(cs.get("day_pages", 3))), ("LAST_WEEK", int(cs.get("week_pages", 10)))):
            for c in gql.game_clips(game, period, pages):
                ch = by_login.get(c.get("broadcaster") or "")
                if ch is None:
                    CATEGORY_OTHERS[c.get("broadcaster") or ""] = CATEGORY_OTHERS.get(c.get("broadcaster") or "", 0) + int(c.get("views") or 0)
                    continue
                c["channel"] = ch["name"]
                if period == "LAST_WEEK":
                    c["window"] = "top"
                out.append(c)
    return out


CATEGORY_OTHERS: dict = {}


def search_channel(ch: dict, hours: float, now: float, s: dict) -> list[dict]:
    since = now - hours * 3600
    found: list[dict] = []
    gql_clips = fetch_twitch_clips_gql(ch, hours, s) if twitch_login(ch) else None
    if gql_clips is not None:
        found.extend(gql_clips)
    elif twitch_login(ch):
        fresh = fetch_twitch_clips_ytdlp(ch, hours, int(s.get("clip_playlist_end") or 24))
        found.extend(fresh)
        top = s.get("top_window") or {}
        if top.get("enabled") and float(top.get("days") or 7) * 24 > hours:
            # Twitch's clips page is sorted by views within the range: the channel's top clips of the past N days
            seen = {clip_slug(c) for c in fresh}
            for c in fetch_twitch_clips_ytdlp(ch, float(top.get("days") or 7) * 24,
                                              int(top.get("per_channel") or 30)):
                if clip_slug(c) in seen:
                    continue
                c["window"] = "top"
                found.append(c)
    if (ch.get("platform") or "") == "youtube" and ch.get("enabled"):
        found.extend(fetch_youtube_short_videos(ch, hours, int(s.get("clip_playlist_end") or 24)))
    kept = []
    top_since = now - float((s.get("top_window") or {}).get("days") or 7) * 86400
    for c in found:
        c.setdefault("channel", ch["name"])
        if not within_hours(c, top_since if c.get("window") == "top" else since):
            continue
        ok, why = passes_meta_filters(c, ch, s)
        if not ok and why != "not GTA":
            c["_reject"] = why
            continue
        if not ok and why == "not GTA" and (c.get("game") or c.get("_hydrated")):
            c["_reject"] = why
            continue
        kept.append(c)
    return kept


def download_clip(url: str, dest: Path) -> Path:
    """Download a whole official clip (no VOD slices) with yt-dlp, 720p cap."""
    from yt_dlp import YoutubeDL
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    opts = {
        "quiet": True, "no_warnings": True, "noprogress": True,
        "outtmpl": str(dest.with_suffix("")) + ".%(ext)s",
        "merge_output_format": "mp4",
        "format": "best[height<=720][ext=mp4]/best[height<=720]/best",
        "noplaylist": True,
        "socket_timeout": 20,
        "retries": 2,
        "fragment_retries": 2,
        "concurrent_fragment_downloads": 1,
    }
    with YoutubeDL(opts) as ydl:
        ydl.download([url])
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    hits = [h for h in dest.parent.glob(dest.stem + "*")
            if h.is_file() and h.suffix.lower() in {"", ".mp4", ".mkv", ".webm", ".ts"}
            and not h.name.endswith(".ytdl") and h.stat().st_size > 0]
    if not hits:
        raise RuntimeError(f"download produced no media for {url}")
    src = max(hits, key=lambda p: p.stat().st_size)
    if src != dest:
        import shutil
        shutil.move(str(src), str(dest))
    return dest
