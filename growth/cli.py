"""python -m growth run [--out state/growth_params.json]"""
from __future__ import annotations
import argparse
import json
import logging
import statistics
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import analyze as A
from . import collect as C

log = logging.getLogger("growth")
HISTORY_DAYS = 30
HISTORY_MAX = 800


def load_json(path: Path, default):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def merge_history(history: dict, market: list[dict], now: datetime) -> list[dict]:
    """Keep every Short we have seen (30 days) so hour-of-day samples accumulate across daily runs."""
    vids = history.setdefault("videos", {})
    for v in market:
        if not v.get("duration_s") or v["duration_s"] > A.SHORT_MAX_S or v.get("live"):
            continue
        old = vids.get(v["id"], {})
        rec = {
            "first_seen": old.get("first_seen") or now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "last_seen": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "title": v.get("title"), "channel": v.get("channel"), "duration_s": v.get("duration_s"),
            "views": v.get("views"),
            "est_publish_utc": old.get("est_publish_utc") or v.get("est_publish_utc"),
            "hour_precise": bool(old.get("hour_precise") or v.get("hour_precise")),
        }
        vids[v["id"]] = rec
    cutoff = (now - timedelta(days=HISTORY_DAYS)).strftime("%Y-%m-%dT%H:%M:%SZ")
    keep = {k: r for k, r in vids.items() if r["last_seen"] >= cutoff}
    if len(keep) > HISTORY_MAX:
        keep = dict(sorted(keep.items(), key=lambda kv: kv[1]["last_seen"], reverse=True)[:HISTORY_MAX])
    history["videos"] = keep
    out = []
    for vid, r in keep.items():
        pub = A.parse_iso(r.get("est_publish_utc"))
        if not pub:
            continue
        out.append({"id": vid, **r, "age_hours": max(0.1, (now - pub).total_seconds() / 3600)})
    return out


def apply_own_cache(history: dict, raw: dict, now: datetime, posts: list[dict] | None = None) -> list[str]:
    """yt-dlp is sometimes blocked on GitHub runners. Remember per-video upload date/duration and the last subscriber
    count so a partial failure does not make the numbers jump (flagged in `sources`)."""
    own = history.setdefault("own", {"videos": {}, "subscribers": None})
    used = []
    for v in raw.get("videos", []):
        c = own["videos"].setdefault(v["id"], {})
        c.setdefault("first_seen", now.strftime("%Y%m%d"))
        for k in ("upload_date", "duration_s"):
            if v.get(k) is None and c.get(k) is not None:
                v[k] = c[k]
                used.append(f"{k}:{v['id']}")
            elif v.get(k) is not None:
                c[k] = v[k]
    posted = {p.get("youtube_id"): A.parse_iso(p.get("uploaded_at")) for p in posts or []}
    for v in raw.get("videos", []):
        if v.get("upload_date") is None and posted.get(v["id"]):
            v["upload_date"] = posted[v["id"]].strftime("%Y%m%d")      # our own upload log is exact
            used.append(f"upload_date_from_log:{v['id']}")
        if v.get("upload_date") is None:                   # last resort: the day we first saw it (never later than the upload)
            v["upload_date"] = own["videos"][v["id"]]["first_seen"]
            used.append(f"upload_date_first_seen:{v['id']}")
    if raw.get("subscribers") is None and own.get("subscribers") is not None:
        raw["subscribers"] = own["subscribers"]["value"]
        raw["subscribers_source"] = f"last known ({own['subscribers']['seen']})"
        used.append("subscribers")
    elif raw.get("subscribers") is not None:
        own["subscribers"] = {"value": raw["subscribers"], "seen": now.strftime("%Y-%m-%d")}
    return used


def channel_block(raw: dict, now: datetime, posts: list[dict] | None = None) -> tuple[dict, list[dict]]:
    vids = raw.get("videos", [])
    today = now.date()
    posted = {p.get("youtube_id"): p.get("uploaded_at") for p in posts or []}
    rows = []
    for v in vids:
        try:
            d = datetime.strptime(v["upload_date"], "%Y%m%d").date()
        except (TypeError, ValueError):
            pub = A.parse_iso(posted.get(v.get("id")))     # fall back to our own upload log
            d = pub.date() if pub else None
            if d:
                v = {**v, "upload_date": d.strftime("%Y%m%d")}
        rows.append({**v, "date": d})
    in90 = [r for r in rows if r["date"] and (today - r["date"]).days <= 90]
    views_90 = sum(r["views"] or 0 for r in in90)
    dates = [r["date"] for r in rows if r["date"]]
    days_active = max(1, (today - min(dates)).days + 1) if dates else 0
    last14 = [r for r in rows if r["date"] and (today - r["date"]).days < 14]
    window = min(14, days_active) if days_active else 1
    per_day = len(last14) / window if days_active else 0.0
    views = [r["views"] for r in rows if r["views"] is not None]
    block = {
        "handle": raw.get("handle"), "channel_id": raw.get("channel_id"),
        "subscribers": raw.get("subscribers"), "subscribers_source": raw.get("subscribers_source"),
        "shorts_public": len(rows), "total_shorts_views": sum(views),
        "shorts_views_last_90d": views_90, "median_views_per_short": A.median(views),
        "mean_views_per_short": round(sum(views) / len(views), 1) if views else None,
        "days_active": days_active, "first_upload": min(dates).isoformat() if dates else None,
        "recent_shorts": [{"id": r["id"], "title": A.strip_tags(r["title"] or ""), "views": r["views"],
                           "upload_date": r["upload_date"]} for r in rows[:12]],
    }
    block["ypp"] = A.ypp_progress(block, views_90, raw.get("subscribers"), per_day, days_active)
    for k in ("total_channel_views_api", "video_count_api"):
        if raw.get(k) is not None:
            block[k] = raw[k]
    return block, rows


def run(out: Path, history_path: Path, posts_path: Path, now: datetime | None = None, market=None, own=None) -> dict:
    now = A.now_utc(now)
    sources = {}
    market = C.search_market() if market is None else market
    sources["search_rows"] = len(market)
    for v in market:
        if v.get("age_precise") and v.get("age_hours") is not None:
            v["est_publish_utc"] = (now - timedelta(hours=v["age_hours"])).strftime("%Y-%m-%dT%H:%M:%SZ")
            v["hour_precise"] = True
    raw = C.own_channel() if own is None else own
    sources["own_channel_ok"] = bool(raw.get("videos"))
    history = load_json(history_path, {"videos": {}})
    posts = load_json(posts_path, {"posts": []}).get("posts", [])
    fb = apply_own_cache(history, raw, now, posts)
    sources["own_fallbacks"] = {k: sum(1 for x in fb if x.split(":")[0] == k) for k in sorted({x.split(":")[0] for x in fb})}
    key = C.env_key()
    sources["youtube_api"] = C.api_enrich(raw, market, key) if key else {"used": False, "note": "YT_API_KEY not set"}

    hist_videos = merge_history(history, market, now)
    sources["our_posts_known"] = len(posts)

    channel, rows = channel_block(raw, now, posts)
    own_vids = [{"id": r["id"], "title": r["title"], "views": r["views"], "duration_s": r["duration_s"]} for r in rows]
    ours = A.our_performance(own_vids, posts)
    params = A.build_params(now=now, channel=channel, ours=ours, market_videos=market, history_videos=hist_videos,
                            sources=sources)
    if not market and not raw.get("videos"):
        raise SystemExit("no data collected; refusing to overwrite growth_params.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(params, indent=2, ensure_ascii=False) + "\n")
    history_path.write_text(json.dumps(history, separators=(",", ":"), ensure_ascii=False) + "\n")
    return params


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="growth")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", default="state/growth_params.json")
    r.add_argument("--history", default="state/growth_history.json")
    r.add_argument("--our-posts", default="state/our_posts.json")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = run(Path(a.out), Path(a.history), Path(a.our_posts))
    rec = p["recommendations"]
    print("hours:", [w["label"] for w in rec["best_post_hours_ist"]], "| hashtags:", rec["recommended_hashtags"])
    return 0
