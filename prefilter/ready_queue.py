"""GitHub-side ready queue: accepted + prepared clips wait here (state/ready_queue.json) until the box pulls them.

Replaces per-pass webhook wakes. The box marks entries consumed in state/consumed.json (and removes them from the
queue), so an entry is never pulled twice. Expired (>48 h) entries and entries dropped by the cap lose their package.
"""
from __future__ import annotations
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger("prefilter.ready_queue")

DEFAULTS = {"queue_file": "state/ready_queue.json", "consumed_file": "state/consumed.json",
            "max_entries": 30, "expire_hours": 48, "consumed_retention_days": 14}
PACKAGE_KEYS = ("slug", "channel", "url", "title", "duration", "game", "score", "flags", "vod_id", "vod_offset",
                "preroll_seconds", "metrics", "package", "kind", "energy", "chat", "vod_title", "clip_start")


def settings(cfg: dict) -> dict:
    s = dict(DEFAULTS)
    s.update(cfg.get("ready_queue") or {})
    return s


def iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso(s) -> float:
    try:
        return datetime.strptime(str(s), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()
    except (TypeError, ValueError):
        return 0.0


def load(path: str | Path, key: str) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    rows = data.get(key) if isinstance(data, dict) else data
    return [r for r in (rows or []) if isinstance(r, dict)]


def write(path: str | Path, key: str, rows: list[dict], now: float | None = None) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"updated_at": iso(now or time.time()), key: rows}, indent=1, ensure_ascii=False) + "\n",
                 encoding="utf-8")
    return p


def score(e: dict) -> float:
    try:
        return float(e.get("score") or 0)
    except (TypeError, ValueError):
        return 0.0


def sort_key(e: dict):
    return (-score(e), parse_iso(e.get("queued_at")))


def add_entries(queue: list[dict], consumed: list[dict], clips: list[dict], *, now: float | None = None,
                max_entries: int = 30, expire_hours: float = 48) -> tuple[list[dict], list[dict], dict]:
    """Append new clips, drop expired / consumed ones, cap at max_entries by score.

    -> (new_queue, removed_entries, stats). removed_entries are the ones whose package should be deleted.
    """
    now = now or time.time()
    consumed_slugs = {c.get("slug") for c in consumed if c.get("slug")}
    removed, kept, stats = [], [], {"added": 0, "expired": 0, "already_consumed": 0, "capped": 0, "duplicate": 0}
    for e in queue:
        if e.get("slug") in consumed_slugs:
            stats["already_consumed"] += 1
            continue                       # consumed: the box already downloaded the package; age prune handles it
        if now - parse_iso(e.get("queued_at")) > expire_hours * 3600:
            stats["expired"] += 1
            removed.append(e)
            continue
        kept.append(e)
    have = {e.get("slug") for e in kept} | consumed_slugs
    for c in clips:
        slug = c.get("slug")
        if not slug or slug in have:
            stats["duplicate"] += 1
            continue
        entry = {k: c[k] for k in PACKAGE_KEYS if k in c}
        entry["queued_at"] = iso(now)
        kept.append(entry)
        have.add(slug)
        stats["added"] += 1
    kept.sort(key=sort_key)
    if len(kept) > max_entries:
        stats["capped"] = len(kept) - max_entries
        removed.extend(kept[max_entries:])
        kept = kept[:max_entries]
    return kept, removed, stats


def prune_consumed(consumed: list[dict], days: float = 14, now: float | None = None) -> list[dict]:
    now = now or time.time()
    return [c for c in consumed if now - parse_iso(c.get("consumed_at")) <= days * 86400]


def release_tags(entries: list[dict]) -> list[str]:
    return [str((e.get("package") or {}).get("release")) for e in entries if (e.get("package") or {}).get("release")]
