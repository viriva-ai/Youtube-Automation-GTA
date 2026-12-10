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
from . import dedupe as DD
from . import repeat as RP
from . import preroll as PR
from . import prep as PP
from . import ready_queue as RQ
from . import quality as QY
from . import vodscan as VS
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
        "score": final_score(c),
        "flags": list(c.get("flags") or []),
        "vod_id": vod_id or None,
        "vod_offset": vod_offset,
        **({"kind": c["kind"]} if c.get("kind") == "vod_spike" else {}),
        **({"energy": c["energy"]} if c.get("energy") is not None else {}),
        **({"chat": c["chat"]} if c.get("chat") else {}),
        **({"vod_title": c["vod_title"], "clip_start": c.get("clip_start")} if c.get("kind") == "vod_spike" else {}),
        **({"package": c["_package"]} if c.get("_package") else {}),
        **({"metrics": c["_metrics"]} if c.get("_metrics") else {}),
        **({"preroll_seconds": c["_preroll"].get("preroll_seconds")} if c.get("_preroll") else {}),
    }


def final_score(c: dict):
    """Queue order (the box pulls the highest score first): mostly the energy/"crazy" score, plus discovery rank."""
    base = c.get("rank_score") if c.get("rank_score") is not None else c.get("hype_score")
    if c.get("energy") is None:
        return base
    return round(0.7 * float(c["energy"]) + 0.3 * min(1.0, float(base or 0)), 4)


def _age_hours(c: dict) -> float:
    ts = c.get("timestamp")
    return max(0.5, (time.time() - float(ts)) / 3600.0) if ts else 24.0


def reserve_top_window(ranked: list[dict], s: dict) -> tuple[list[dict], int]:
    """Interleave the most-viewed clips of the past-7-days window into the head of the ranking.

    Fresh clips keep priority; every other slot (up to top_window.reserve slots) goes to a top-window clip.
    """
    top = s.get("top_window") or {}
    reserve = int(top.get("reserve") or 0) if top.get("enabled") else 0
    if reserve <= 0:
        return ranked, 0
    pool = sorted([c for c in ranked if c.get("window") == "top"],
                  key=lambda c: float(c.get("views") or 0), reverse=True)[:reserve]
    if not pool:
        return ranked, 0
    ids = {id(c) for c in pool}
    rest = [c for c in ranked if id(c) not in ids]
    out, pi, fi = [], 0, 0
    while fi < len(rest) or pi < len(pool):
        if fi < len(rest):
            out.append(rest[fi]); fi += 1
        if pi < len(pool):
            out.append(pool[pi]); pi += 1
    return out, len(pool)


def top_window_extra(tail: list[dict], s: dict) -> list[dict]:
    """Top-window clips outside the normal hydrate budget that still get a category lookup (flat lists carry none)."""
    top = s.get("top_window") or {}
    n = int(top.get("hydrate_extra") or 0) if top.get("enabled") else 0
    return [c for c in tail if c.get("window") == "top"][:n] if n > 0 else []


def _safe(slug: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in slug)[:80] or "clip"


def _filter_and_prep(cands: list[dict], cfg: dict, cap: int, work: Path, rejected: list, notes: dict, *,
                     update_state: bool, publish: bool, vod_lookup=None) -> list[dict]:
    """Best-first: moment dedupe -> usable VOD pre-roll -> prep package. Stops at `cap` accepted clips.

    Clips without a downloaded file (no-media mode) only get the dedupe check.
    """
    dcfg, pcfg, kcfg = DD.settings(cfg), PR.settings(cfg), PP.settings(cfg)
    vod_lookup = vod_lookup or D.clip_vod_info
    sent_path = Path(cfg["_base_dir"]) / dcfg["state_file"]
    sent = DD.prune(DD.load_sent(sent_path), float(dcfg["retention_days"])) if dcfg["enabled"] else []
    posted_rows = RP.load_rows(Path(cfg["_base_dir"]) / RP.settings(cfg)["posted_file"])
    # posted moments (seeded from our upload log) count for the +-90 s VOD dedupe too
    # separate list: `sent` is what gets written back to sent_moments.json, posted history must not leak into it
    dedupe_rows = list(sent)
    dedupe_rows.extend(r for r in posted_rows if r.get("vod_id") or r.get("slug"))
    stats = {"duplicate": 0, "repeat": 0, "not_gta": 0, "no_preroll": 0, "prepped": 0, "prep_failed": 0,
             "garbled": 0, "visual_repeat": 0, "flat": 0, "no_package": 0}
    qcfg = QY.qsettings(cfg)
    chan_by_name = {(ch.get("name") or "").lower(): ch for ch in _safe_channels(cfg)} if qcfg["enabled"] else {}
    rcfg = RP.settings(cfg)
    history: list[dict] = []
    if rcfg["enabled"]:
        history = RP.recent(list(sent) + posted_rows, float(rcfg["days"]))
    out: list[dict] = []
    for c in cands:
        if len(out) >= cap:
            break
        slug = D.clip_slug(c) or ""
        if (c.get("vod_id") is None or c.get("vod_offset") is None) and "twitch.tv/" in (c.get("url") or ""):
            info = vod_lookup(slug) or {}
            c["vod_id"], c["vod_offset"] = info.get("vod_id"), info.get("vod_offset")
            if info.get("clip_game") and not c.get("game"):
                c["game"] = info["clip_game"]
            if info.get("vod_game"):
                c["vod_game"] = info["vod_game"]
        if D.non_gta_category(c, settings(cfg)):
            c["_reject"] = f"clip category is not GTA ({D.clip_category(c)})"
            rejected.append(c)
            stats["not_gta"] += 1
            continue
        if rcfg["enabled"]:
            rep = RP.find_title_repeat(history, c, rcfg)
            if rep:
                c["_reject"] = f"repeat moment (same clip title as {rep.get('kind', 'sent')} {rep.get('slug')})"
                rejected.append(c)
                stats["repeat"] += 1
                continue
        if dcfg["enabled"]:
            dup = DD.find_duplicate(dedupe_rows, slug, c.get("vod_id"), c.get("vod_offset"), float(dcfg["window_seconds"]))
            if dup:
                c["_reject"] = f"duplicate moment (already sent {dup.get('slug') or dup.get('vod_id')})"
                rejected.append(c)
                stats["duplicate"] += 1
                continue
        clip_path = c.get("_clip_path")
        if clip_path and qcfg["enabled"] and qcfg.get("visual_repeat", True):
            try:
                from .media import sample_frames
                frames, _ = sample_frames(Path(clip_path), fps=1.0, width=160)
                c["_vhash"] = QY.dhash_frames(frames)
                vrep, vscore = QY.find_visual_repeat(QY_recent(history, qcfg), c.get("channel") or "", c["_vhash"], qcfg)
                if vrep:
                    c["_reject"] = (f"repeat moment (same scene as {vrep.get('kind', 'sent')} {vrep.get('slug')}, "
                                    f"{vscore:.0%} of frames match)")
                    rejected.append(c)
                    stats["visual_repeat"] += 1
                    continue
            except Exception as e:
                log.info("visual hash failed for %s: %s", slug, str(e)[:120])
        if clip_path and pcfg["enabled"]:
            pkg_dir = Path(clip_path).parent / "pkg"
            src = PR.build_source(cfg, Path(clip_path), c.get("vod_id"), c.get("vod_offset"), pkg_dir)
            if not src["ok"]:
                if pcfg.get("require", True):
                    c["_reject"] = f"no usable pre-roll: {src['reason']}"
                    rejected.append(c)
                    stats["no_preroll"] += 1
                    continue
            if src["ok"] and rcfg["enabled"] and rcfg.get("transcript", True):
                try:
                    tp = pkg_dir / "transcript.json"
                    if not tp.exists():
                        tr = PP.transcribe(pkg_dir / "source.mp4", kcfg["whisper_model"])
                        tp.write_text(json.dumps(tr, ensure_ascii=False), encoding="utf-8")
                    words = RP.keywords(RP.read_transcript(pkg_dir))
                except Exception as e:
                    log.warning("transcript for repeat check failed for %s: %s", slug, str(e)[:160])
                    words = set()
                rep, score = RP.find_transcript_repeat(history, c, words, rcfg)
                if rep:
                    c["_reject"] = (f"repeat moment (transcript overlap {score} with "
                                    f"{rep.get('kind', 'sent')} {rep.get('slug')})")
                    rejected.append(c)
                    stats["repeat"] += 1
                    continue
                if words:
                    c["_keywords"] = sorted(words)
                if qcfg["enabled"]:
                    try:
                        tr = json.loads((pkg_dir / "transcript.json").read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        tr = {}
                    total = float(src.get("preroll_seconds") or 0) + float(src.get("clip_seconds") or c.get("duration") or 30)
                    langs = QY.channel_languages(chan_by_name.get((c.get("channel") or "").lower()), qcfg)
                    probs = QY.transcript_problems(tr, total, langs, qcfg) if tr.get("words") is not None else []
                    if probs:
                        c["_reject"] = "; ".join(probs)
                        rejected.append(c)
                        stats["garbled"] += 1
                        continue
                    en = QY.energy_score(c.get("_media_details") or {}, words=len(tr.get("words") or []),
                                         clip_seconds=total, transcript=str(tr.get("text") or ""), chat=c.get("chat"),
                                         views=c.get("views"), age_hours=_age_hours(c))
                    c["energy"], c["_energy_parts"] = en["energy"], en["parts"]
                    if c.get("_media_details") and en["energy"] < float(qcfg["min_energy"]):
                        c["_reject"] = f"flat clip (energy {en['energy']})"
                        rejected.append(c)
                        stats["flat"] += 1
                        continue
            if src["ok"] and kcfg["enabled"]:
                try:
                    _attach_package(c, pkg_dir, src, cfg, kcfg, work, publish)
                    stats["prepped"] += 1
                except Exception as e:                 # the box falls back to its own download path
                    log.warning("prep failed for %s: %s", slug, str(e)[:200])
                    c["_prep_error"] = str(e)[:200]
                    stats["prep_failed"] += 1
            if src["ok"]:
                c["_preroll"] = {k: v for k, v in src.items() if k != "ok"}
            if c.get("kind") == "vod_spike" and publish and not (c.get("_package") or {}).get("url"):
                # our own VOD cut: the box has no safe fallback download for it, so it must ship as a package
                c["_reject"] = "vod moment without a published package"
                rejected.append(c)
                stats["no_package"] += 1
                continue
        out.append(c)
        if dcfg["enabled"]:
            before_n = len(sent)
            DD.record(sent, slug, c.get("vod_id"), c.get("vod_offset"), c.get("channel") or "",
                      title=c.get("title") or "", keywords=c.get("_keywords"), vhash=c.get("_vhash"))
            if dedupe_rows is not sent:
                dedupe_rows.extend(sent[before_n:])
        if rcfg["enabled"]:
            history.append({"slug": slug, "channel": c.get("channel") or "", "title": c.get("title") or "",
                            "keywords": c.get("_keywords") or [], "at": time.time(), "kind": "sent",
                            "vhash": c.get("_vhash") or []})
    if dcfg["enabled"] and update_state and out:
        DD.save_sent(sent_path, sent, float(dcfg["retention_days"]))
    notes["prep"] = stats
    return out


def QY_recent(history: list[dict], qcfg: dict) -> list[dict]:
    cutoff = time.time() - float(qcfg.get("visual_days", 7)) * 86400
    return [r for r in history if r.get("vhash") and float(r.get("at") or 0) >= cutoff]


def _attach_package(c: dict, pkg_dir: Path, src: dict, cfg: dict, kcfg: dict, work: Path, publish: bool) -> None:
    slug = D.clip_slug(c) or "clip"
    tar = work / "packages" / f"pkg-{_safe(slug)}.tar.gz"
    tar.parent.mkdir(parents=True, exist_ok=True)
    meta = {"slug": slug, "channel": c.get("channel"), "vod_id": c.get("vod_id"), "vod_offset": c.get("vod_offset"),
            "energy": c.get("energy"), "kind": c.get("kind") if c.get("kind") == "vod_spike" else None,
            "title": c.get("title"), "vod_title": c.get("vod_title"), "game": c.get("game"),
            "chat": c.get("chat")}
    manifest = PP.build_package(meta, pkg_dir, src, cfg, tar)
    pkg = {"preroll_seconds": src.get("preroll_seconds"), "bytes": manifest["bytes"], "version": manifest["version"]}
    if publish and kcfg["publish"]:
        pkg.update(PP.publish(tar, slug, cfg, manifest["summary"]))
    else:
        pkg["path"] = str(tar)
    c["_package"] = pkg
    c["_metrics"] = manifest["summary"]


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
    # GTA 6 category directory, filtered to permitted channels (finds clips the per-channel lists missed)
    try:
        have = {D.clip_slug(c) for c in all_cands}
        extra = [c for c in D.category_scan(channels, s) if D.clip_slug(c) not in have]
        all_cands.extend(extra)
        notes["category_scan_added"] = len(extra)
        if D.CATEGORY_OTHERS:
            notes["category_top_unpermitted"] = sorted(D.CATEGORY_OTHERS.items(), key=lambda x: -x[1])[:25]
    except Exception as e:
        log.warning("category scan failed: %s", str(e)[:160])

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
    ranked, top_reserved = reserve_top_window(ranked, s)
    if top_reserved:
        notes["top_window_reserved"] = top_reserved
    by_name = {c["name"].lower(): c for c in channels}
    hydrate_budget = int(s.get("media_top") or 8) * 2
    done = 0
    hydrate_order = ranked[:hydrate_budget] + top_window_extra(ranked[hydrate_budget:], s)
    for c in hydrate_order:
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
            # GQL rows carry their category, so metadata rejects are free to repeat: keep them out of seen_slugs
            if D.clip_slug(c) and c.get("source") != "gql":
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
        scanned: set[str] = set()
        for c in to_scan:
            slug = D.clip_slug(c) or "clip"
            if slug in scanned:                    # same clip listed under two channel names
                continue
            scanned.add(slug)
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
                log.info("screen %s ok=%s reject=%s reaction=%s", slug, result["ok"], result["reject"],
                         (result.get("details") or {}).get("reaction"))
                c["_media_details"] = result.get("details") or {}
                media_results.append({"slug": slug, "ok": result["ok"], "reject": result["reject"],
                                      "flags": result["flags"],
                                      "reaction": (result.get("details") or {}).get("reaction")})
                if result["ok"]:
                    survivors.append(c)
                    c["_clip_path"] = str(dest)       # kept for pre-roll + prep; removed after that stage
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
                if not c.get("_clip_path"):
                    shutil.rmtree(dest_dir, ignore_errors=True)
        # clips ranked below the media budget stay unseen so a later run can pick them up
        notes["media_scanned"] = len(media_results)
        # VOD chat-spike moments nobody clipped (cut from the VOD here, then the same screens as a clip)
        try:
            known = [c for c in all_cands if c.get("vod_id") and int(c.get("views") or 0) >= int(s.get("min_views") or 0)]
            spikes, vnotes = VS.scan(cfg, channels, known, update_state=update_state)
            notes["vodscan"] = vnotes
            for c in spikes:
                slug = c["slug"]
                dest_dir = work / _safe(slug)
                dest = dest_dir / "source.mp4"
                try:
                    VS.cut_moment(c, dest)
                    result = apply_filters(dest, cfg, yamnet)
                    c["flags"] = list(result.get("flags") or [])
                    c["_media_details"] = result.get("details") or {}
                    media_results.append({"slug": slug, "ok": result["ok"], "reject": result["reject"],
                                          "flags": result["flags"], "kind": "vod_spike", "chat": c.get("chat")})
                    if result["ok"]:
                        survivors.append(c)
                        c["_clip_path"] = str(dest)
                    else:
                        c["_reject"] = "; ".join(result["reject"])
                        rejected.append(c)
                except Exception as e:
                    log.warning("vod moment %s failed: %s", slug, str(e)[:160])
                finally:
                    if not c.get("_clip_path"):
                        shutil.rmtree(dest_dir, ignore_errors=True)
        except Exception as e:
            log.exception("vod scan failed")
            notes["vodscan"] = {"error": str(e)[:200]}

    if update_state and newly_seen:
        save_seen(state_path, seen | newly_seen)
        notes["new_seen"] = len(newly_seen)

    # dedupe by URL, twitch.tv only, then keep only the best few so the judging side stays cheap
    _seen_urls, _uniq = set(), []
    for c in survivors:     # quick energy (no transcript yet) decides who gets prepped first
        c["_energy0"] = QY.energy_score(c.get("_media_details") or {}, chat=c.get("chat"), views=c.get("views"),
                                        age_hours=_age_hours(c))["energy"]
    for c in sorted(survivors, key=lambda x: float(x.get("_energy0") or 0), reverse=True):
        u = (c.get("url") or "").split("?")[0].rstrip("/").lower()
        if c.get("kind") == "vod_spike":
            u = "vod:" + str(c.get("slug"))
        elif not u or "twitch.tv/" not in u:
            continue
        if u in _seen_urls:
            continue
        _seen_urls.add(u)
        _uniq.append(c)
    _cap = int((cfg.get("deepsearch") or {}).get("max_survivors") or 4)
    notes["survivors_before_cap"] = len(_uniq)
    survivors = _filter_and_prep(_uniq, cfg, _cap, work, rejected, notes, update_state=update_state,
                                 publish=update_state)
    # leftover work media must never be committed
    if work.exists():
        for leftover in work.glob("**/*"):
            if leftover.is_file() and leftover.suffix.lower() in {".mp4", ".mkv", ".webm", ".ts", ".part"}:
                try:
                    leftover.unlink()
                except OSError:
                    pass

    payload = {"clips": [payload_clip(c, vod_lookup=D.clip_vod_info) for c in survivors if D.clip_slug(c) or c.get("url")]}
    for c in _uniq:
        if c.get("_clip_path"):
            shutil.rmtree(Path(c["_clip_path"]).parent, ignore_errors=True)
    if out_path:
        Path(out_path).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # ---- delivery: ready queue in the repo (default) or the old webhook
    deliver = str(cfg.get("deliver") or "queue").lower()
    queue_result = None
    notify_result = None
    if deliver == "queue":
        qcfg = RQ.settings(cfg)
        base = Path(cfg["_base_dir"])
        qpath, cpath = base / qcfg["queue_file"], base / qcfg["consumed_file"]
        queue = RQ.load(qpath, "queue")
        consumed = RQ.prune_consumed(RQ.load(cpath, "consumed"), float(qcfg["consumed_retention_days"]))
        queue, removed, qstats = RQ.add_entries(queue, consumed, payload["clips"],
                                                max_entries=int(qcfg["max_entries"]),
                                                expire_hours=float(qcfg["expire_hours"]))
        queue_result = {**qstats, "queue_size": len(queue), "dry_run": not update_state}
        if update_state:
            RQ.write(qpath, "queue", queue)
            if cpath.exists():
                RQ.write(cpath, "consumed", consumed)
            if update_state:
                queue_result["packages_deleted"] = PP.delete_releases(cfg, RQ.release_tags(removed))
                queue_result["packages_pruned"] = PP.prune_releases(cfg, protect=RQ.release_tags(queue))
        notify_result = {"skipped": "deliver=queue (no webhook)"}
    elif notify and payload["clips"]:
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
        "queue": queue_result,
    }
    return report


def _safe_channels(cfg: dict) -> list[dict]:
    try:
        return permitted_channels(cfg, None)
    except Exception:
        return []
