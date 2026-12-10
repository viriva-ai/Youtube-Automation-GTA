"""Twitch public GraphQL (the same anonymous web client yt-dlp uses; no tokens, no login).

Used for deep clip listings (100 per page, with the clip's own category, VOD id and VOD offset, so no per-clip
hydrate is needed), the GTA 6 category clip directory, VOD chapter lists and chat replay sampling.
"""
from __future__ import annotations
import json
import logging
import time
from datetime import datetime, timezone

log = logging.getLogger("prefilter.gql")

_IE = None


def _ie():
    global _IE
    if _IE is None:
        import yt_dlp
        from yt_dlp.extractor.twitch import TwitchClipsIE
        _IE = TwitchClipsIE(yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "socket_timeout": 20}))
    return _IE


def query(q: str, tries: int = 3, note: str = "gql") -> dict:
    """-> data dict ({} on failure, never raises)."""
    last = None
    for i in range(tries):
        try:
            r = _ie()._download_base_gql("prefilter", {"query": q}, note, fatal=True) or {}
            if r.get("errors") and not r.get("data"):
                raise RuntimeError(json.dumps(r["errors"])[:200])
            return r.get("data") or {}
        except Exception as e:  # network blip / rate limit
            last = e
            time.sleep(1.5 * (i + 1))
    log.info("gql failed (%s): %s", note, str(last)[:160])
    return {}


def _ts(iso: str | None) -> float | None:
    if not iso:
        return None
    try:
        return datetime.strptime(iso[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        return None


def _q(s: str) -> str:
    return json.dumps(str(s))


CLIP_FIELDS = ("slug title viewCount createdAt durationSeconds videoOffsetSeconds language "
               "game{name} video{id} broadcaster{login}")


def clip_from_node(n: dict, channel: str | None = None) -> dict:
    login = ((n.get("broadcaster") or {}).get("login") or channel or "").lower()
    slug = n.get("slug") or ""
    vid = (n.get("video") or {}).get("id")
    return {
        "kind": "clip", "platform": "twitch", "channel": channel or login, "broadcaster": login,
        "title": n.get("title") or "",
        "url": f"https://www.twitch.tv/{login}/clip/{slug}" if login and slug else "",
        "clip_id": slug, "slug": slug,
        "views": int(n.get("viewCount") or 0),
        "timestamp": _ts(n.get("createdAt")),
        "duration": float(n.get("durationSeconds") or 0) or None,
        "game": ((n.get("game") or {}).get("name") or ""),
        "vod_id": str(vid) if vid else None,
        "vod_offset": float(n["videoOffsetSeconds"]) if vid and n.get("videoOffsetSeconds") is not None else None,
        "language": (n.get("language") or "").lower(),
        "_hydrated": True,          # the clip's own category is known from GQL
        "source": "gql",
    }


def user_clips(login: str, period: str = "LAST_MONTH", pages: int = 2, first: int = 100,
               sort: str = "VIEWS_DESC") -> list[dict] | None:
    """A channel's clips (most viewed first). None when GQL failed (caller falls back to yt-dlp)."""
    out, after, ok = [], None, False
    for _ in range(max(1, pages)):
        cur = f", after:{_q(after)}" if after else ""
        q = (f'query{{user(login:{_q(login)}){{clips(first:{first}{cur}, criteria:{{period:{period}, sort:{sort}}})'
             f'{{pageInfo{{hasNextPage}} edges{{cursor node{{{CLIP_FIELDS}}}}}}}}}}}')
        d = query(q, note=f"clips {login}")
        clips = ((d.get("user") or {}).get("clips")) if d else None
        if clips is None:
            break
        ok = True
        edges = clips.get("edges") or []
        out.extend(clip_from_node(e.get("node") or {}, login) for e in edges if e.get("node"))
        after = edges[-1].get("cursor") if edges else None
        if not (clips.get("pageInfo") or {}).get("hasNextPage") or not after:
            break
    return out if ok else None


def game_clips(game: str, period: str = "LAST_WEEK", pages: int = 5, first: int = 100,
               languages: list[str] | None = None) -> list[dict]:
    """Most-viewed clips of a whole category (all broadcasters). Filtered to permitted channels by the caller."""
    out, after = [], None
    lang = f", languages:[{','.join(l.upper() for l in languages)}]" if languages else ""
    for _ in range(max(1, pages)):
        cur = f", after:{_q(after)}" if after else ""
        q = (f'query{{game(name:{_q(game)}){{clips(first:{first}{cur}, criteria:{{period:{period}, sort:VIEWS_DESC{lang}}})'
             f'{{pageInfo{{hasNextPage}} edges{{cursor node{{{CLIP_FIELDS}}}}}}}}}}}')
        d = query(q, note=f"game clips {game}")
        clips = ((d.get("game") or {}).get("clips")) if d else None
        if not clips:
            break
        edges = clips.get("edges") or []
        out.extend(clip_from_node(e.get("node") or {}) for e in edges if e.get("node"))
        after = edges[-1].get("cursor") if edges else None
        if not (clips.get("pageInfo") or {}).get("hasNextPage") or not after:
            break
    return out


def user_vods(login: str, first: int = 6) -> list[dict]:
    """Recent archives with game chapters. -> [{id, title, length, created, game, recording, chapters:[(start,dur,game)]}]"""
    q = (f'query{{user(login:{_q(login)}){{videos(first:{first}, type:ARCHIVE, sort:TIME){{edges{{node{{'
         'id title lengthSeconds createdAt status game{name} '
         'moments(momentRequestType:VIDEO_CHAPTER_MARKERS){edges{node{positionMilliseconds durationMilliseconds '
         'description}}}}}}}}')
    d = query(q, note=f"vods {login}")
    out = []
    for e in (((d.get("user") or {}).get("videos") or {}).get("edges") or []):
        n = e.get("node") or {}
        chapters = []
        for m in ((n.get("moments") or {}).get("edges") or []):
            mn = m.get("node") or {}
            chapters.append((float(mn.get("positionMilliseconds") or 0) / 1000.0,
                             float(mn.get("durationMilliseconds") or 0) / 1000.0, mn.get("description") or ""))
        out.append({"id": str(n.get("id")), "title": n.get("title") or "", "length": float(n.get("lengthSeconds") or 0),
                    "created": _ts(n.get("createdAt")), "game": ((n.get("game") or {}).get("name") or ""),
                    "recording": (n.get("status") or "").upper() == "RECORDING", "chapters": chapters})
    return out


def chat_window(vod_id: str, offset: float) -> list[tuple[float, str]] | None:
    """Chat replay messages from `offset` on (one page, ~a few seconds to a minute). None on failure."""
    q = (f'query{{video(id:{_q(vod_id)}){{comments(contentOffsetSeconds:{int(offset)}){{edges{{node{{'
         'contentOffsetSeconds message{fragments{text}}}}}}}')
    d = query(q, tries=2, note="chat")
    if not d or not d.get("video"):
        return None
    edges = ((d["video"].get("comments") or {}).get("edges")) or []
    out = []
    for e in edges:
        n = e.get("node") or {}
        txt = " ".join(str(f.get("text") or "") for f in ((n.get("message") or {}).get("fragments") or []))
        out.append((float(n.get("contentOffsetSeconds") or 0), txt))
    return out
