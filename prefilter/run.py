"""Orchestrate discovery, cheap filters, optional webhook notify, and seen-slug state."""
from __future__ import annotations
import json
import logging
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

from . import discover as D
from .channels import permitted_channels
from .config import load_config
from .state import load_seen, save_seen
from .webhook import post_survivors

log = logging.getLogger("prefilter")


def settings(cfg: dict) -> dict:
    s = {
        "hours": 24,
        "clip_playlist_end": 24,
        "media_top": 8,
        "min_duration": 10,
        "max_duration": 60,
        "min_views": 3,
        "boost_keywords": [],
        "boost_weight": 0.6,
    }
    s.update(cfg.get("deepsearch") or {})
    return s


def payload_clip(c: dict, vod_lookup=None) -> dict:
    """Survivor entry for the webhook. vod_id/vod_offset (when known) let the editor pull pre-roll context."""
    vod_id, vod_offset = c.get("vod_id"), c.get("vod_offset")
    if (vod_id is None or vod_offset is None) and vod_lookup is not None and "twitch.tv/" in (c.get("url") or ""):
        info = vod_lookup(D.clip_slug(c) or "") or {}
        vod_id, vod_offset = info.get("vod_id"), info.get("vod_offset")
    return {
        "slug": D.clip_slug(c),
        "channel": c.get("channel") or "",
        "url": c.get("url") or "",
        "title": c.get("title") or "",
        "duration": c.get("duration"),
        "game": c.get("game") or "",
        "score": c.get("rank_score") if c.get("rank_score") is not None else c.get("hype_score"),
        "flags": list(c.get("flags") or []),
        "vod_id": vod_id or None,
        "vod_offset": vod_offset,
    }


def run_prefilter(cfg: dict | None = None, *, hours: float | None = None, only: list[str] | None = None,
                  media_top: int | None = None, work_dir: str | Path | None = None,
                  run_media: bool = True, update_state: bool = True,
                  notify: bool = False, out_path: str | Path | None = None) -> dict:
    cfg = cfg or load_config()
    s = settings(cfg)
    if hours is not None:
        s["hours"] = hours
    if media_top is not None:
        s["media_top"] = media_top
    hours = float(s["hours"])
    now = time.time()
    channels = permitted_channels(cfg, only)
    state_path = Path(cfg.get("state_file") or "state/seen_slugs.json")
    seen = load_seen(state_path)
    newly_seen: set[str] = set()

    all_cands: list[dict] = []
    notes: dict = {"channels": [c["name"] for c in channels]}
    errors = []
    for ch in channels:
        try:
            all_cands.extend(D.search_channel(ch, hours, now, s))
        except Exception as e:
            log.exception("search failed for %s", ch.get("name"))
            errors.append(f"{ch.get('name')}: {e}")
    if errors:
        notes["errors"] = errors

    # drop already-seen slugs (duplicate-by-clip-slug)
    fresh, skipped_seen, rejected = [], [], []
    for c in all_cands:
        slug = D.clip_slug(c)
        if slug and slug in seen:
            c["_reject"] = "already seen"
            skipped_seen.append(c)
            continue
        fresh.append(c)

    # rank, then hydrate the top unhydrated so we can apply the GTA game-tag check
    for c in fresh:
        c["hype_score"] = D.hype_score(c, now)
        c["rank_score"] = D.rank_score(c, s, now)
    ranked = sorted(fresh, key=lambda c: c.get("rank_score") or 0, reverse=True)
    by_name = {c["name"].lower(): c for c in channels}
    hydrate_budget = int(s.get("media_top") or 8) * 2
    done = 0
    for c in ranked:
        if done >= hydrate_budget:
            break
        if c.get("kind") != "clip" or c.get("game") or c.get("_hydrated"):
            continue
        ch = by_name.get((c.get("channel") or "").lower())
        if not ch:
            continue
        hydrated = D.hydrate_clip(c, ch)
        c.update(hydrated)
        done += 1
    notes["hydrated"] = done

    kept = []
    for c in ranked:
        ch = by_name.get((c.get("channel") or "").lower()) or {"name": c.get("channel"), "permission": {}}
        ok, why = D.passes_meta_filters(c, ch, s)
        if not ok:
            c["_reject"] = why
            rejected.append(c)
            if D.clip_slug(c):
                newly_seen.add(D.clip_slug(c))
            continue
        if not D.require_gta_after_hydrate(c):
            # unhydrated clips without a game tag can still go to media if we have a GTA title later;
            # once hydrated (or game present) they must have a GTA signal
            if c.get("game") or c.get("_hydrated"):
                c["_reject"] = "not GTA"
                rejected.append(c)
                if D.clip_slug(c):
                    newly_seen.add(D.clip_slug(c))
                continue
            # still no game and no GTA in the title: drop
            c["_reject"] = "not GTA"
            rejected.append(c)
            if D.clip_slug(c):
                newly_seen.add(D.clip_slug(c))
            continue
        kept.append(c)

    # media screens on the top N kept clips
    survivors = []
    media_results = []
    work = Path(work_dir or Path(cfg["_base_dir"]) / "work")
    work.mkdir(parents=True, exist_ok=True)
    media_n = int(s.get("media_top") or 8)
    to_scan = kept[:media_n] if run_media else []
    if not run_media:
        survivors = list(kept)
        for c in survivors:
            c.setdefault("flags", [])
    else:
        yamnet = (cfg.get("models") or {}).get("yamnet")
        from .media import apply_filters, media_duration
        for c in to_scan:
            slug = D.clip_slug(c) or "clip"
            safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in slug)[:80]
            dest_dir = work / safe
            dest = dest_dir / "source.mp4"
            try:
                if not c.get("url"):
                    c["_reject"] = "missing url"
                    rejected.append(c)
                    continue
                log.info("downloading %s (%s)", slug, c.get("channel"))
                D.download_clip(c["url"], dest)
                dur = media_duration(dest)
                if dur:
                    c["duration"] = dur
                result = apply_filters(dest, cfg, yamnet)
                c["flags"] = list(result.get("flags") or [])
                media_results.append({"slug": slug, "ok": result["ok"], "reject": result["reject"],
                                      "flags": result["flags"]})
                if result["ok"]:
                    survivors.append(c)
                else:
                    c["_reject"] = "; ".join(result["reject"])
                    rejected.append(c)
                if slug:
                    newly_seen.add(slug)
            except Exception as e:
                log.warning("media filter failed for %s: %s", slug, e)
                media_results.append({"slug": slug, "ok": False, "reject": [f"media error: {e}"], "flags": []})
                # do not mark seen: retry next run
            finally:
                shutil.rmtree(dest_dir, ignore_errors=True)
        # clips ranked below the media budget stay unseen so a later run can pick them up
        notes["media_scanned"] = len(media_results)

    # leftover work media must never be committed
    if work.exists():
        for leftover in work.glob("**/*"):
            if leftover.is_file() and leftover.suffix.lower() in {".mp4", ".mkv", ".webm", ".ts", ".part"}:
                try:
                    leftover.unlink()
                except OSError:
                    pass

    if update_state and newly_seen:
        save_seen(state_path, seen | newly_seen)
        notes["new_seen"] = len(newly_seen)

    # dedupe by URL, twitch.tv only, then keep only the best few so the judging side stays cheap
    _seen_urls, _uniq = set(), []
    for c in sorted(survivors, key=lambda x: float(x.get("score") or 0), reverse=True):
        u = (c.get("url") or "").split("?")[0].rstrip("/").lower()
        if not u or "twitch.tv/" not in u or u in _seen_urls:
            continue
        _seen_urls.add(u)
        _uniq.append(c)
    _cap = int((cfg.get("deepsearch") or {}).get("max_survivors") or 4)
    notes["survivors_before_cap"] = len(_uniq)
    survivors = _uniq[:_cap]
    payload = {"clips": [payload_clip(c, vod_lookup=D.clip_vod_info) for c in survivors if D.clip_slug(c) or c.get("url")]}
    if out_path:
        Path(out_path).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    notify_result = None
    if notify and payload["clips"]:
        try:
            notify_result = post_survivors(payload)
        except Exception as e:
            log.exception("webhook notify failed")
            notify_result = {"error": str(e)}
    elif notify:
        notify_result = {"skipped": "no survivors"}

    report = {
        "hours": hours,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "notes": notes,
        "counts": {
            "searched_channels": len(channels),
            "raw": len(all_cands),
            "already_seen": len(skipped_seen),
            "rejected": len(rejected),
            "kept_meta": len(kept),
            "survivors": len(payload["clips"]),
        },
        "clips": payload["clips"],
        "rejected_sample": [
            {"slug": D.clip_slug(c), "channel": c.get("channel"), "title": c.get("title"),
             "reason": c.get("_reject")}
            for c in rejected[:25]
        ],
        "media": media_results,
        "notify": notify_result,
    }
    return report
