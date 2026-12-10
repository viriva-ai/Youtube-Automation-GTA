"""Moment dedupe: never send the same stream moment twice (same VOD within +-N s, or the same clip slug)."""
from __future__ import annotations
import json
import time
from pathlib import Path

DEFAULTS = {"enabled": True, "window_seconds": 90.0, "retention_days": 14, "state_file": "state/sent_moments.json"}


def settings(cfg: dict) -> dict:
    s = dict(DEFAULTS)
    s.update(cfg.get("dedupe") or {})
    return s


def load_sent(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    rows = data.get("moments") if isinstance(data, dict) else data
    return [r for r in (rows or []) if isinstance(r, dict)]


def prune(rows: list[dict], retention_days: float, now: float | None = None) -> list[dict]:
    cutoff = (now if now is not None else time.time()) - retention_days * 86400
    return [r for r in rows if float(r.get("at") or 0) >= cutoff]


def save_sent(path: str | Path, rows: list[dict], retention_days: float = 14, now: float | None = None) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(prune(rows, retention_days, now), key=lambda r: float(r.get("at") or 0))
    p.write_text(json.dumps({"updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now or time.time())),
                             "moments": rows}, indent=1) + "\n", encoding="utf-8")
    return p


def find_duplicate(rows: list[dict], slug: str | None, vod_id: str | None, vod_offset: float | None,
                   window: float = 90.0) -> dict | None:
    """The earlier sent moment this candidate repeats, or None."""
    for r in rows:
        if slug and r.get("slug") == slug:
            return r
        if vod_id and vod_offset is not None and str(r.get("vod_id") or "") == str(vod_id) \
                and r.get("vod_offset") is not None and abs(float(r["vod_offset"]) - float(vod_offset)) <= window:
            return r
    return None


def record(rows: list[dict], slug: str | None, vod_id: str | None, vod_offset: float | None,
           channel: str = "", now: float | None = None, title: str = "", keywords=None, vhash=None) -> list[dict]:
    row = {"slug": slug or "", "vod_id": str(vod_id) if vod_id else "", "vod_offset": vod_offset,
           "channel": channel, "at": round(now if now is not None else time.time(), 1)}
    if title:
        row["title"] = title
    if keywords:
        row["keywords"] = sorted(keywords)[:80]
    if vhash:
        row["vhash"] = list(vhash)[:30]
    rows.append(row)
    return rows
