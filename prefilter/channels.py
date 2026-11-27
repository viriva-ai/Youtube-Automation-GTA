"""Permitted / tolerated channel list (from channels.yaml + streamers.csv)."""
from __future__ import annotations
import csv
import logging
import re
from pathlib import Path
from urllib.parse import urlparse

log = logging.getLogger("prefilter.channels")

ALLOWED_STATUS = {"verified", "tolerated"}


def twitch_login_from_url(url: str) -> str:
    if not url:
        return ""
    p = urlparse(url)
    host = (p.netloc or "").lower()
    if "twitch.tv" not in host:
        return ""
    part = (p.path or "/").strip("/").split("/")[0]
    return part.lower() if part else ""


def youtube_handle_from_url(url: str) -> str:
    if not url:
        return ""
    p = urlparse(url)
    if "youtube.com" not in (p.netloc or "").lower() and "youtu.be" not in (p.netloc or "").lower():
        return ""
    path = (p.path or "").strip("/")
    if path.startswith("@"):
        return path.split("/")[0]
    m = re.search(r"(channel/|c/|user/)([^/]+)", path)
    if m:
        return m.group(2)
    return path.split("/")[0] if path else ""


def check_channel(ch: dict, allow_tolerated: bool = True) -> tuple[bool, str]:
    perm = ch.get("permission") or {}
    status = (perm.get("status") or ch.get("status") or "").strip().lower()
    if status == "tolerated":
        if allow_tolerated:
            return True, "ok (tolerated)"
        return False, "tolerated and allow_tolerated is false"
    if status != "verified":
        return False, f"status is {status or 'missing'}"
    plats = perm.get("allowed_platforms") or ch.get("allowed_platforms") or []
    if not plats:
        return False, "no allowed_platforms"
    return True, "ok"


def _from_csv_row(row: dict) -> dict:
    url = (row.get("channel") or "").strip()
    platform = (row.get("platform") or "").strip().lower() or "twitch"
    name = (row.get("name") or "").strip()
    login = twitch_login_from_url(url) if platform == "twitch" else ""
    return {
        "name": (login or re.sub(r"[^a-z0-9_]+", "_", name.lower())).strip("_") or name,
        "display_name": name,
        "platform": platform,
        "url": url,
        "enabled": False,
        "permission": {
            "status": (row.get("status") or "").strip().lower(),
            "source_url": row.get("source_url") or "",
            "terms": row.get("terms_summary") or "",
            "checked_on": row.get("checked_on") or "",
            "allowed_platforms": ["youtube_shorts", "instagram_reels"],
        },
    }


def load_streamers_csv(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    with p.open(encoding="utf-8", newline="") as f:
        return [_from_csv_row(r) for r in csv.DictReader(f)]


def permitted_channels(cfg: dict, only: list[str] | None = None) -> list[dict]:
    """Verified + (optionally) tolerated channels, minus the never-clip list."""
    import yaml
    allow = bool(cfg.get("allow_tolerated", True))
    blocked = {b.lower() for b in (cfg.get("blocked_channels") or ["lysium"])}
    want = {n.lower() for n in (only or [])}
    raw: list[dict] = []
    ch_path = cfg.get("channels_file")
    if ch_path and Path(ch_path).exists():
        data = yaml.safe_load(Path(ch_path).read_text(encoding="utf-8")) or {}
        if isinstance(data, dict) and data.get("channels"):
            raw = list(data["channels"])
            if data.get("blocked_channels"):
                blocked |= {b.lower() for b in data["blocked_channels"]}
            if "allow_tolerated" in data:
                allow = bool(data["allow_tolerated"]) if cfg.get("allow_tolerated", True) else False
        elif isinstance(data, list):
            raw = data
    if not raw and cfg.get("streamers_csv"):
        raw = load_streamers_csv(cfg["streamers_csv"])
        log.info("loaded %d rows from streamers.csv", len(raw))

    out, seen = [], set()
    for ch in raw:
        name = (ch.get("name") or "").lower()
        display = (ch.get("display_name") or name).lower()
        login = twitch_login_from_url(ch.get("url") or "") or (ch.get("twitch_login") or "")
        keys = {name, display, login.lower()} if login else {name, display}
        if name in blocked or display in blocked or (login and login.lower() in blocked):
            log.info("skip %s: never-clip list", name)
            continue
        if want and not (keys & want):
            continue
        ok, why = check_channel(ch, allow)
        if not ok:
            log.debug("skip %s: %s", name, why)
            continue
        if name in seen:
            continue
        seen.add(name)
        out.append(ch)
    return out


def twitch_login(ch: dict) -> str:
    if (ch.get("platform") or "twitch") == "twitch":
        return (ch.get("twitch_login") or twitch_login_from_url(ch.get("url") or "") or ch.get("name") or "").lower()
    mirror = ch.get("chat_mirror") or {}
    if mirror.get("platform") == "twitch" and mirror.get("channel"):
        return str(mirror["channel"]).lower()
    return ""
