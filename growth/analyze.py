"""Pure analytics: no network, no files. collect.py gathers the data; cli.py wires everything together."""
from __future__ import annotations
import math
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

from . import guardrails as G

IST = timezone(timedelta(hours=5, minutes=30))
SHORT_MAX_S = 90          # peers counted as "short-form" (ours are 10-60 s)
TITLE_HOOK_MAX = 60       # recommended hook length (characters, before the streamer/#GTA6 tags)

# Shorts YPP thresholds (verified against YouTube Help, support.google.com/youtube/answer/94522 and /72851, Dec 2026).
YPP_TIERS = [
    {"name": "expanded (fan funding)", "subs": 500, "shorts_views_90d": 3_000_000, "public_uploads_90d": 3,
     "unlocks": "memberships, Super Chat/Thanks, Shopping (no ad revenue yet)"},
    {"name": "full (ad revenue share)", "subs": 1_000, "shorts_views_90d": 10_000_000, "public_uploads_90d": 0,
     "unlocks": "Shorts feed ads revenue share, watch-page ads, Premium"},
]
YPP_NOTES = [
    "Counts only engaged public Shorts views (loops and private/unlisted/ad views excluded), so public view counts overstate it a little.",
    "YouTube announced updated YPP terms from 1 Feb 2027; third-party coverage reports new ad-revenue applicants then need about 20M Shorts views in 90 days. Re-check YouTube Help before applying.",
]

# Weak prior for hour-of-day (IST) used only until real samples exist. Audience for GTA 6 streamers is mostly
# Americas + Europe: late evening IST ~ European afternoon / US morning, 00-03 IST ~ US afternoon after school/work.
PRIOR_HOUR_WEIGHT = {h: 0.2 for h in range(24)}
PRIOR_HOUR_WEIGHT.update({20: 0.6, 21: 0.8, 22: 0.9, 23: 0.8, 0: 0.9, 1: 0.9, 2: 0.8, 3: 0.6, 17: 0.5, 18: 0.5, 19: 0.5})


def now_utc(now=None) -> datetime:
    return (now or datetime.now(timezone.utc)).astimezone(timezone.utc)


def ist_hour(dt: datetime) -> int:
    return dt.astimezone(IST).hour


def parse_iso(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        d = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def median(xs):
    xs = [x for x in xs if x is not None]
    return float(statistics.median(xs)) if xs else None


def pct(xs, q):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return float(xs[lo] + (xs[hi] - xs[lo]) * (k - lo))


# ---------------------------------------------------------------- YPP progress
def ypp_progress(channel: dict, views_90d: int, subs: int | None, shorts_per_day: float, days_active: float,
                 tiers=YPP_TIERS) -> dict:
    """Progress and the run-rate needed. Shorts views are a rolling 90-day figure, so the target is a daily rate."""
    cur_rate = views_90d / max(1.0, min(90.0, days_active)) if days_active else 0.0
    out = []
    for t in tiers:
        need_day = t["shorts_views_90d"] / 90.0
        out.append({
            "tier": t["name"], "unlocks": t["unlocks"],
            "subs_target": t["subs"], "subs_now": subs,
            "subs_pct": round(100.0 * (subs or 0) / t["subs"], 2),
            "subs_missing": max(0, t["subs"] - (subs or 0)),
            "shorts_views_target_90d": t["shorts_views_90d"], "shorts_views_now_90d": views_90d,
            "views_pct": round(100.0 * views_90d / t["shorts_views_90d"], 3),
            "views_per_day_needed": round(need_day),
            "views_per_day_now": round(cur_rate, 1),
            "rate_multiple_needed": round(need_day / cur_rate, 1) if cur_rate > 0 else None,
            "avg_views_per_short_needed": round(need_day / shorts_per_day) if shorts_per_day > 0 else None,
            "public_uploads_90d_needed": t["public_uploads_90d"],
        })
    return {"tiers": out, "notes": YPP_NOTES, "shorts_per_day_now": round(shorts_per_day, 2)}


# ---------------------------------------------------------------- title analysis
EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF]")
HASHTAG_RE = re.compile(r"#\w+")

TITLE_STYLES = {
    "action_then_twist": re.compile(r"(…|\.\.\.|\bthen\b|\bbut\b|\bonly to\b|\buntil\b|\bso (?:he|she|they)\b)", re.I),
    "reaction": re.compile(r"\breact(?:s|ed|ion|ing)?\b|\breacts?\b|\breaction\b", re.I),
    "first_time": re.compile(r"\bfirst\b|\bnew\b|\bjust\b", re.I),
    "question": re.compile(r"\?"),
    "how_to": re.compile(r"\bhow to\b|\bguide\b|\btips?\b|\btrick\b|\bglitch\b", re.I),
    "all_caps_shout": re.compile(r"\b[A-Z]{4,}\b.*\b[A-Z]{4,}\b"),
    "found_discovered": re.compile(r"\bfound\b|\bdiscover\w*\b|\bturns? out\b|\bdidn'?t expect\b|\bwait\b", re.I),
}


def strip_tags(title: str) -> str:
    return re.sub(r"\s+", " ", HASHTAG_RE.sub("", title or "")).strip()


def title_styles(title: str) -> list[str]:
    t = title or ""
    out = [k for k, rx in TITLE_STYLES.items() if rx.search(t)]
    if EMOJI_RE.search(t):
        out.append("emoji")
    return out


def tokens(title: str) -> list[str]:
    t = strip_tags(title).lower()
    ws = re.findall(r"[a-z][a-z0-9']{2,}", t)
    return [w.strip("'") for w in ws if w.strip("'") not in G.STOPWORDS]


def velocity(v: dict, min_age_h: float = 3.0) -> float | None:
    if v.get("views") is None or not v.get("age_hours"):
        return None
    return v["views"] / max(min_age_h, v["age_hours"])


def top_slice(videos: list[dict], frac: float = 0.35, min_n: int = 5) -> list[dict]:
    """High performers: top `frac` by views-per-hour (falls back to total views)."""
    scored = sorted(videos, key=lambda v: (velocity(v) if velocity(v) is not None else (v.get("views") or 0) / 1e4),
                    reverse=True)
    n = max(min_n, int(math.ceil(len(scored) * frac)))
    return scored[:n]


def title_patterns(videos: list[dict]) -> dict:
    """Which title styles over-index among high performers (lift = share in top / share overall)."""
    vids = [v for v in videos if v.get("title")]
    if len(vids) < 8:
        return {"sample": len(vids), "styles": [], "stats": {}}
    top = top_slice(vids)
    allc, topc = Counter(), Counter()
    for v in vids:
        allc.update(set(title_styles(v["title"])))
    for v in top:
        topc.update(set(title_styles(v["title"])))
    styles = []
    for k in set(allc) | set(topc):
        share_all = allc[k] / len(vids)
        share_top = topc[k] / len(top)
        if allc[k] < 3:
            continue
        ex = next((strip_tags(v["title"]) for v in top if k in title_styles(v["title"]) and G.text_ok(v["title"])), None)
        styles.append({"style": k, "share_top": round(share_top, 2), "share_all": round(share_all, 2),
                       "lift": round(share_top / share_all, 2) if share_all else None, "example": ex})
    styles.sort(key=lambda s: (s["lift"] or 0), reverse=True)
    lens = [len(strip_tags(v["title"])) for v in top]
    stats = {
        "top_median_hook_chars": median(lens),
        "top_median_hashtags": median([len(HASHTAG_RE.findall(v["title"])) for v in top]),
        "top_emoji_share": round(sum(1 for v in top if EMOJI_RE.search(v["title"])) / len(top), 2),
        "top_n": len(top),
    }
    return {"sample": len(vids), "styles": styles[:8], "stats": stats}


def keyword_scores(videos: list[dict], k: int = 20) -> list[dict]:
    """Keywords of fast-rising titles. score = sum(log10(1+velocity)) so one viral video cannot dominate."""
    sc, cnt = defaultdict(float), Counter()
    for v in videos:
        vel = velocity(v)
        if vel is None or not G.text_ok(v.get("title", "")):
            continue
        for w in set(tokens(v["title"])):
            if G.SEXUAL_RE.search(w) or G.LEAK_RE.search(w):
                continue
            sc[w] += math.log10(1 + vel)
            cnt[w] += 1
    rows = [{"keyword": w, "score": round(s, 2), "videos": cnt[w]} for w, s in sc.items() if cnt[w] >= 2]
    rows.sort(key=lambda r: r["score"], reverse=True)
    return rows[:k]


def hashtag_scores(videos: list[dict], k: int = 20) -> list[dict]:
    sc, cnt = defaultdict(float), Counter()
    for v in videos:
        vel = velocity(v)
        if vel is None:
            vel = (v.get("views") or 0) / 24.0
        for tag in set(t.lower() for t in HASHTAG_RE.findall(v.get("title", ""))):
            if not G.tag_ok(tag):
                continue
            sc[tag] += math.log10(1 + vel)
            cnt[tag] += 1
    rows = [{"tag": t, "score": round(s, 2), "videos": cnt[t]} for t, s in sc.items() if cnt[t] >= 2]
    rows.sort(key=lambda r: r["score"], reverse=True)
    return rows[:k]


CANON_TAGS = {"#gta6": "#GTA6", "#gtavi": "#GTAVI", "#shorts": "#Shorts", "#gaming": "#Gaming",
              "#gta6gameplay": "#GTA6Gameplay", "#rockstargames": "#RockstarGames", "#streamerclips": "#StreamerClips",
              "#funnymoments": "#FunnyMoments", "#gamingclips": "#GamingClips", "#gamingshorts": "#GamingShorts"}


def canon_tag(tag: str) -> str:
    t = "#" + tag.lstrip("#")
    return CANON_TAGS.get(t.lower(), t)


def recommended_hashtags(scores: list[dict], max_tags: int = 8) -> list[str]:
    """4-8 relevant tags. Always #GTA6 first; trending ones only if relevant (GTA topic or generic gaming)."""
    out = ["#GTA6"]
    for r in scores:
        tag = r["tag"]
        low = tag.lower()
        relevant = low in G.GENERIC_TAGS or re.search(r"gta|rockstar|lucia|jason|leonida|vicecity|gaming", low)
        if relevant and G.tag_ok(tag) and low not in [o.lower() for o in out]:
            out.append(canon_tag(tag))
        if len(out) >= max_tags:
            break
    for base in ("#Shorts", "#GTAVI", "#Gaming", "#StreamerClips"):
        if len(out) >= 4:
            break
        if base.lower() not in [o.lower() for o in out]:
            out.append(base)
    return out[:max_tags]


# ---------------------------------------------------------------- hour of day
def _norm01(d: dict[int, float]) -> dict[int, float]:
    vals = list(d.values())
    lo, hi = min(vals), max(vals)
    return {h: (v - lo) / (hi - lo) if hi > lo else 0.5 for h, v in d.items()}


def market_hour_curve(videos: list[dict], k_shrink: float = 3.0) -> tuple[dict[int, float], int]:
    """IST hour -> shrunk mean log10(1+velocity) for videos whose publish hour is known precisely."""
    by_h = defaultdict(list)
    n = 0
    for v in videos:
        pub = parse_iso(v.get("est_publish_utc"))
        vel = velocity(v)
        if pub is None or vel is None or not v.get("hour_precise", True):
            continue
        by_h[ist_hour(pub)].append(math.log10(1 + vel))
        n += 1
    if n < 6:
        return {}, n
    gm = sum(sum(x) for x in by_h.values()) / n
    raw = {}
    for h in range(24):
        # 3-hour smoothing (h-1, h, h+1): publish times are fuzzy and samples are small
        xs = [x for dh in (-1, 0, 1) for x in by_h.get((h + dh) % 24, [])]
        raw[h] = (sum(xs) + k_shrink * gm) / (len(xs) + k_shrink)
    return raw, n


def our_hour_curve(rows: list[dict], k_shrink: float = 2.0) -> tuple[dict[int, float], int]:
    """rows: [{'posted_utc','views'}]. Same idea on our own posts (log views)."""
    by_h = defaultdict(list)
    for r in rows:
        pub = parse_iso(r.get("posted_utc"))
        if pub is None or r.get("views") is None:
            continue
        by_h[ist_hour(pub)].append(math.log10(1 + r["views"]))
    n = sum(len(x) for x in by_h.values())
    if n < 5:
        return {}, n
    gm = sum(sum(x) for x in by_h.values()) / n
    raw = {}
    for h in range(24):
        xs = [x for dh in (-1, 0, 1) for x in by_h.get((h + dh) % 24, [])]
        raw[h] = (sum(xs) + k_shrink * gm) / (len(xs) + k_shrink)
    return raw, n


def blend_hours(market: dict, n_market: int, ours: dict, n_ours: int) -> tuple[dict[int, float], dict]:
    w_m = min(1.0, n_market / 60.0) * 0.6 if market else 0.0
    w_o = min(1.0, n_ours / 25.0) * 0.3 if ours else 0.0
    w_p = 1.0 - w_m - w_o
    pm = _norm01(market) if market else {h: 0.0 for h in range(24)}
    po = _norm01(ours) if ours else {h: 0.0 for h in range(24)}
    score = {h: w_m * pm[h] + w_o * po[h] + w_p * PRIOR_HOUR_WEIGHT[h] for h in range(24)}
    conf = "high" if w_m + w_o >= 0.7 else "medium" if w_m + w_o >= 0.35 else "low"
    return score, {"weights": {"market": round(w_m, 2), "ours": round(w_o, 2), "prior": round(w_p, 2)},
                   "market_sample": n_market, "ours_sample": n_ours, "confidence": conf}


def best_windows(score: dict[int, float], width: int = 2, top: int = 3) -> list[dict]:
    """Top non-overlapping `width`-hour windows (IST)."""
    cands = []
    for h in range(24):
        hrs = [(h + i) % 24 for i in range(width)]
        cands.append((sum(score[x] for x in hrs) / width, h))
    cands.sort(reverse=True)
    chosen, used = [], set()
    for s, h in cands:
        hrs = {(h + i) % 24 for i in range(width)}
        if hrs & used:
            continue
        chosen.append({"start_hour": h, "end_hour": (h + width) % 24, "score": round(s, 3),
                       "label": f"{h:02d}:00-{(h + width) % 24:02d}:00 IST"})
        used |= hrs
        if len(chosen) >= top:
            break
    return chosen


# ---------------------------------------------------------------- our own performance
def our_performance(videos: list[dict], posts: list[dict]) -> dict:
    """videos: our public Shorts [{id,title,views,duration_s,upload_date}], posts: export of upload_log rows."""
    by_id = {p.get("youtube_id"): p for p in posts if p.get("youtube_id")}
    rows = []
    for v in videos:
        p = by_id.get(v["id"], {})
        rows.append({
            "id": v["id"], "title": v.get("title", ""), "views": v.get("views"), "duration_s": v.get("duration_s"),
            "streamer": norm_streamer(p.get("channel") or _streamer_from_title(v.get("title", ""))),
            "posted_utc": p.get("uploaded_at"),
            "styles": title_styles(v.get("title", "")),
        })

    def group(keyfn):
        g = defaultdict(list)
        for r in rows:
            for k in (keyfn(r) if callable(keyfn) else []):
                if r["views"] is not None:
                    g[k].append(r["views"])
        return {k: {"n": len(x), "median_views": median(x), "mean_views": round(sum(x) / len(x), 1)} for k, x in g.items()}

    def length_bucket(r):
        d = r.get("duration_s")
        return [] if not d else ["<=20s" if d <= 20 else "21-30s" if d <= 30 else "31-45s" if d <= 45 else ">45s"]

    by_hour = group(lambda r: [f"{ist_hour(parse_iso(r['posted_utc'])):02d}h IST"] if parse_iso(r.get("posted_utc")) else [])
    views = [r["views"] for r in rows if r["views"] is not None]
    return {
        "n_shorts": len(rows),
        "median_views": median(views), "mean_views": round(sum(views) / len(views), 1) if views else None,
        "best": sorted(({"id": r["id"], "title": strip_tags(r["title"]), "views": r["views"], "streamer": r["streamer"]}
                        for r in rows if r["views"] is not None), key=lambda r: r["views"], reverse=True)[:3],
        "by_streamer": group(lambda r: [r["streamer"] or "unknown"]),
        "by_title_style": group(lambda r: r["styles"] or ["plain"]),
        "by_length": group(length_bucket),
        "by_hour_ist": by_hour,
        "hour_rows": [{"posted_utc": r["posted_utc"], "views": r["views"]} for r in rows if r["posted_utc"]],
        "note": "Small sample: views are not age-adjusted (older posts had more time), treat as a weak signal.",
    }


def norm_streamer(name: str | None) -> str | None:
    """'ishowspeed_yt' and 'IShowSpeed' are the same streamer; 'caseoh_' == 'caseoh'."""
    if not name:
        return None
    n = re.sub(r"(_yt|_twitch|_kick)$", "", name.strip().lower()).strip("_")
    return n or None


def _streamer_from_title(title: str) -> str | None:
    tags = [t for t in HASHTAG_RE.findall(title or "") if t.lower() not in ("#gta6", "#shorts")]
    return tags[0].lstrip("#").lower() if tags else None


# ---------------------------------------------------------------- assemble
def target_length(videos: list[dict]) -> dict:
    top = [v["duration_s"] for v in top_slice([v for v in videos if v.get("duration_s")]) if v.get("duration_s")]
    if len(top) < 5:
        return {"min_s": 15, "max_s": 45, "median_top_s": None, "source": "default"}
    med = median(top)
    lo, hi = pct(top, 0.25), pct(top, 0.75)
    return {"min_s": int(max(12, min(lo, 30))), "max_s": int(min(60, max(hi, 25))), "median_top_s": med, "source": "market top performers"}


def build_params(*, now: datetime, channel: dict, ours: dict, market_videos: list[dict], history_videos: list[dict],
                 sources: dict) -> dict:
    now = now_utc(now)
    shorts = [v for v in market_videos if v.get("duration_s") and v["duration_s"] <= SHORT_MAX_S and not v.get("live")]
    fresh = [v for v in shorts if v.get("age_hours") and v["age_hours"] <= 24 * 7]
    hist_shorts = [v for v in history_videos if v.get("duration_s") and v["duration_s"] <= SHORT_MAX_S]
    kw_pool = fresh if len(fresh) >= 10 else shorts
    mk, n_mk = market_hour_curve(hist_shorts)
    ok_, n_ok = our_hour_curve(ours.get("hour_rows", []))
    score, hours_meta = blend_hours(mk, n_mk, ok_, n_ok)
    tp = title_patterns(shorts if len(shorts) >= 8 else [v for v in market_videos if (v.get("duration_s") or 999) <= 180])
    hook_med = (tp.get("stats") or {}).get("top_median_hook_chars")
    hook_max = int(min(TITLE_HOOK_MAX, max(40, hook_med))) if hook_med else TITLE_HOOK_MAX
    tag_scores = hashtag_scores(shorts)
    top_examples = [{"id": v["id"], "title": strip_tags(v["title"]), "channel": v.get("channel"), "views": v.get("views"),
                     "duration_s": v.get("duration_s"), "age_hours": round(v["age_hours"], 1) if v.get("age_hours") else None}
                    for v in top_slice(fresh or shorts)[:8] if G.text_ok(v["title"])]
    return {
        "version": 1,
        "generated_at_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "generated_at_ist": now.astimezone(IST).strftime("%Y-%m-%d %H:%M IST"),
        "sources": sources,
        "channel": channel,
        "ours": {k: v for k, v in ours.items() if k != "hour_rows"},
        "trends": {
            "sample_shorts": len(shorts), "sample_fresh_7d": len(fresh), "history_hour_sample": n_mk,
            "top_recent_shorts": top_examples,
            "trending_this_week": keyword_scores(fresh, 10) if len(fresh) >= 6 else [],
            "title_patterns_observed": tp,
            "hour_score_ist": {f"{h:02d}": round(s, 3) for h, s in score.items()},
        },
        "recommendations": {
            "best_post_hours_ist": best_windows(score),
            "best_post_hours_meta": hours_meta,
            "trending_keywords": [r["keyword"] for r in keyword_scores(kw_pool, 12)],
            "recommended_hashtags": recommended_hashtags(tag_scores),
            "title_patterns": house_title_patterns(tp, hook_max),
            "title_hook_max_chars": hook_max,
            "target_length_s": target_length(shorts),
            "guardrails": [
                "Title must truthfully describe what happens in the clip; no leak/ending/spoiler bait, no sexual wording.",
                "Use a trending keyword or tag only when it is true for the clip.",
                "4-8 hashtags total, no engagement-bait tags (#fyp, #viral), never exceed pacing caps.",
                "GTA-only, permitted streamers only, existing credit lines unchanged.",
            ],
        },
    }


def house_title_patterns(tp: dict, hook_max: int) -> list[dict]:
    """Our house patterns (truthful by construction) ordered by how much the matching style over-indexes in the market."""
    lift = {s["style"]: s.get("lift") or 1.0 for s in (tp.get("styles") or [])}
    pats = [
        {"name": "streamer_action_twist", "template": "<Streamer> <what they did>… <what happened next> <emoji>",
         "example": "Speed thought a guy was robbing him in GTA 6… so he threw hands 💀",
         "market_lift": lift.get("action_then_twist"), "rule": "front-load the streamer name, hook <= %d chars" % hook_max},
        {"name": "streamer_found_discovery", "template": "<Streamer> found <thing> in GTA 6… <reaction>",
         "example": "Rubius found the GTA 6 fire truck hose can shove cars", "market_lift": lift.get("found_discovered"),
         "rule": "only when the clip really shows the discovery"},
        {"name": "streamer_reacts", "template": "<Streamer> reacts to <what> in GTA 6",
         "example": "xQc reacts to GTA 6's jail intro", "market_lift": lift.get("reaction"),
         "rule": "only when the clip is mostly the reaction"},
        {"name": "first_time_moment", "template": "<Streamer>'s first <thing> in GTA 6",
         "example": "CaseOh's first motorbike ride in GTA 6", "market_lift": lift.get("first_time"),
         "rule": "only when it truly is a first for the streamer in this stream"},
    ]
    pats.sort(key=lambda p: (p["market_lift"] or 1.0), reverse=True)
    return pats
