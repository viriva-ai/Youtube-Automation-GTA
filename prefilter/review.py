"""Lean-review prep: everything the posting routine used to work out by reading many images and tool outputs.

Written into each prep package (deterministic, no model judgement):
  plan_draft.json   prefilled plan (box plan schema + `_gh` block): suggested timings, exclude/mute ranges, caption slots,
                    narrator word budgets, credit text from the streamer's permission, risk flags
  review_grid.jpg   ONE grid of 12-16 key frames, each stamped with its source time (PRE = pre-roll footage)
  review.txt        short digest: timings, flags, metrics, timed transcript around the payoff, what to write

All times are SOURCE seconds of the package's source.mp4 (pre-roll included). Every function degrades to "less info"
instead of raising, so a prep failure never blocks a package.
"""
from __future__ import annotations
import logging
import re
from pathlib import Path

import numpy as np

log = logging.getLogger("prefilter.review")

# ---------------------------------------------------------------- deterministic wordlists
# Slurs get MUTED in the render (profanity is already bleeped by the box). Patterns tolerate stretched letters.
SLUR_RE = re.compile(
    r"\b("
    r"n+[i1!]+g+[ae3]+r*s*|n+[i1!]+g+[a]+h*s*|"          # n-word family
    r"f+[a@]+g+(?:[o0]+t+s*)?s*|"                           # f-slur
    r"r+[e3]+t+[a@]+r+d+(?:ed|s)?|"                         # r-word
    r"tr+[a@]+n+(?:y|ies)|"
    r"ch+[i1]+n+k+s*|k+[i1]+k+[e3]+s*|sp+[i1]+c+s*"
    r")\b", re.I)
# story-progress words that suggest late-game/ending footage (the box also bans leaked-ending phrases)
LATE_STORY_RE = re.compile(
    r"\b(final(?:e)?(?:\s+(?:mission|chapter|boss|cutscene|ending))?|ending|end\s*credits|credits|last\s+mission|"
    r"chapter\s*(?:1[0-9]|[2-9][0-9])|campaign\s+(?:finale|ending)|spoilers?|leak(?:ed|s)?|finished\s+the\s+game|beat\s+the\s+game)\b",
    re.I)


def slur_mutes(words: list[dict], pad: float = 0.05) -> list[dict]:
    out = []
    for w in words or []:
        t = str(w.get("text") or "")
        if SLUR_RE.search(t):
            out.append({"start": round(max(0.0, float(w["start"]) - pad), 2), "end": round(float(w["end"]) + pad, 2),
                        "kind": "slur"})
    # merge touching ranges
    out.sort(key=lambda r: r["start"])
    merged: list[dict] = []
    for r in out:
        if merged and r["start"] <= merged[-1]["end"] + 0.05:
            merged[-1]["end"] = max(merged[-1]["end"], r["end"])
        else:
            merged.append(dict(r))
    return merged


def late_story_hits(*texts: str) -> list[str]:
    seen, hits = set(), []
    for t in texts:
        for m in LATE_STORY_RE.finditer(t or ""):
            k = m.group(0).lower()
            if k not in seen:
                seen.add(k)
                hits.append(m.group(0))
    return hits


# ---------------------------------------------------------------- per-second screen states
def frame_states(frames: np.ndarray, fps: float = 1.0) -> list[dict]:
    """Per sampled frame: black / static / menu / cutscene (same heuristics as media.frame_screens, but kept per frame)."""
    from .media import hud_presence, letterboxed
    n = len(frames)
    if n == 0:
        return []
    bright = [float(f.mean(2).mean()) for f in frames]
    lbox = letterboxed(frames)
    hud = hud_presence(frames)
    diffs = [None] + [float(np.mean(np.abs(frames[i].astype(np.int16) - frames[i - 1].astype(np.int16)))) for i in range(1, n)]
    out = []
    for i in range(n):
        black = bright[i] < 35
        static = diffs[i] is not None and diffs[i] < 4.0
        no_hud = hud is None or hud[i] < 0.35
        out.append({"t": round(i / fps, 2), "black": bool(black), "static": bool(static),
                    "menu": bool(static and no_hud and not black), "cutscene": bool(lbox[i] or (hud is not None and hud[i] < 0.35))})
    return out


def state_runs(states: list[dict], key: str, fps: float, min_len: float, lo: float, hi: float) -> list[list[float]]:
    """Contiguous runs of `key` that overlap [lo, hi], length >= min_len seconds. -> [[start, end]]."""
    runs, s = [], None
    for i, st in enumerate(states + [{key: False, "t": states[-1]["t"] + 1 / fps if states else 0}]):
        if st.get(key) and s is None:
            s = st["t"]
        elif not st.get(key) and s is not None:
            a, b = s, st["t"]
            s = None
            if b - a >= min_len and b > lo and a < hi:
                runs.append([round(a, 2), round(b, 2)])
    return runs


def nsfw_hits(frames: np.ndarray, fps: float = 1.0, score: float = 0.45) -> dict:
    """NudeNet on the 1 fps frames -> {available, exposed:[t], suggestive:[t]} (times in source seconds)."""
    from .media import NSFW_EXPOSED, NSFW_SUGGESTIVE
    try:
        from nudenet import NudeDetector
        det = NudeDetector()
    except Exception as e:
        return {"available": False, "error": str(e)[:120]}
    exp, sug = [], []
    for i, fr in enumerate(frames):
        try:
            raw = det.detect(np.ascontiguousarray(fr)) or []
        except Exception:
            continue
        cl = {o.get("class") or o.get("label") or "" for o in raw if o.get("score", 0) >= score}
        if cl & NSFW_EXPOSED:
            exp.append(round(i / fps, 1))
        if cl & NSFW_SUGGESTIVE:
            sug.append(round(i / fps, 1))
    n = max(1, len(frames))
    return {"available": True, "exposed": exp, "suggestive": sug,
            "exposed_ratio": round(len(exp) / n, 3), "suggestive_ratio": round(len(sug) / n, 3)}


# ---------------------------------------------------------------- credit (from the streamer's permission)
def credit_info(cfg: dict, channel: str) -> dict:
    """Overlay text + description line + required caption terms, mirroring the box (credit_text / permission_credit_line)."""
    ch = None
    try:
        from .channels import permitted_channels
        got = permitted_channels(cfg, only=[channel])
        ch = got[0] if got else None
    except Exception as e:
        log.debug("credit lookup failed: %s", e)
    if not ch:
        return {"channel": channel, "known": False}
    name = ch.get("display_name") or ch.get("name") or channel
    perm = ch.get("permission") or {}
    pf = ch.get("platform", "twitch")
    overlay = (ch.get("credit_overlay") or {"twitch": f"twitch.tv/{ch.get('name')}", "kick": f"kick.com/{ch.get('name')}"}.get(pf)
               or f"{name} on YouTube")
    status = str(perm.get("status") or "").strip().lower()
    if status == "tolerated":
        line = f"Clip from {name}'s stream; {name} allows community clipping."
    elif perm.get("source_url"):
        line = f"Clipped with permission ({perm['source_url']})."
    else:
        line = ""
    return {"channel": channel, "known": True, "display_name": name, "status": status, "overlay": f"🎥 {name} · {overlay}"
            if not overlay.endswith("on YouTube") else f"🎥 {overlay}",
            "description_line": line, "required_caption": list(perm.get("required_caption") or []),
            "allowed_platforms": list(perm.get("allowed_platforms") or []),
            "terms": str(perm.get("terms") or "")[:300],
            "never_say": "Clipped with permission" if status == "tolerated" else None}


# ---------------------------------------------------------------- key frames, grid
def pick_key_frames(sug: dict, preroll: float, dur: float, n: int = 16) -> list[float]:
    """Source seconds of the frames worth looking at: pre-roll, setup, payoff (dense), reaction, tail."""
    if dur <= 0:
        return []
    ss = sug.get("setup_start", max(0.0, preroll))
    ps = sug.get("payoff_start", ss + 5)
    pk = sug.get("payoff_peak", ps + 0.5)
    re_ = sug.get("reaction_end", min(dur, pk + 8))
    c: list[float] = []
    if preroll > 3:
        c += [1.0, preroll * 0.55]
    else:
        c += [0.5]
    span = max(0.5, ps - 0.4 - ss)
    c += [ss + span * k / 4 for k in range(0, 5)]
    c += [ps - 0.4, ps + 0.3, pk, pk + 0.9]
    rr = max(0.5, re_ - (pk + 1.6))
    c += [pk + 1.6 + rr * k / 3 for k in range(0, 4)]
    c += [min(dur - 0.5, re_ + 1.5), dur - 0.6]
    c = sorted({round(min(max(0.2, t), dur - 0.2), 1) for t in c})
    # drop near-duplicates (< 0.6 s apart) keeping the payoff ones
    keep: list[float] = []
    for t in c:
        if keep and t - keep[-1] < 0.6:
            continue
        keep.append(t)
    while len(keep) > n:                                    # thin the least informative (setup/tail) evenly
        gaps = [(keep[i + 1] - keep[i - 1], i) for i in range(1, len(keep) - 1) if not (ps - 0.5 <= keep[i] <= pk + 1.0)]
        if not gaps:
            break
        keep.pop(min(gaps)[1])
    return keep[:n]


def review_grid(src: Path, times: list[float], out: Path, preroll: float, sug: dict, cols: int = 4, tile_w: int = 400) -> bool:
    """One JPEG: tiles stamped '<t>s' (+ PRE for pre-roll, PAY near the payoff peak). Returns True when written."""
    import cv2
    import subprocess
    if not times:
        return False
    tiles = []
    pk = sug.get("payoff_peak")
    for t in times:
        raw = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(src), "-frames:v", "1",
                              "-vf", f"scale={tile_w}:-2", "-f", "image2pipe", "-vcodec", "mjpeg", "-"],
                             capture_output=True).stdout
        if not raw:
            continue
        im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            continue
        tag = f"{t:g}s"
        if t < preroll:
            tag += " PRE"
        elif pk is not None and abs(t - pk) <= 0.6:
            tag += " PAYOFF"
        col = (0, 215, 255) if t < preroll else ((80, 80, 255) if "PAYOFF" in tag else (255, 255, 255))
        cv2.rectangle(im, (0, 0), (14 + 12 * len(tag), 26), (0, 0, 0), -1)
        cv2.putText(im, tag, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
        tiles.append(im)
    if not tiles:
        return False
    h, w = tiles[0].shape[:2]
    rows = (len(tiles) + cols - 1) // cols
    canvas = np.zeros((rows * h, cols * w, 3), np.uint8)
    for i, im in enumerate(tiles):
        r, c = divmod(i, cols)
        canvas[r * h:(r + 1) * h, c * w:(c + 1) * w] = cv2.resize(im, (w, h))
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), canvas, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return True


# ---------------------------------------------------------------- the draft + digest
def narrator_hint(sug: dict, intro_windows: list[dict], wps: float = 2.7) -> dict:
    avail = max(0.0, sug.get("payoff_start", 0) - sug.get("setup_start", 0) - 0.5) if sug else 0.0
    win = intro_windows[0] if intro_windows else None
    secs = (win["end"] - win["start"]) if win else avail
    return {"intro_seconds": round(min(secs, avail) if avail else secs, 1),
            "intro_max_words": int(min(12, max(0, min(secs, avail or secs)) * wps)),
            "outro_max_words": 10, "intro_window": win,
            "style": "casual, contractions, reactive; intro teases without giving the payoff; outro = quick verdict/joke"}


def _transcript_block(lines: list[dict], lo: float, hi: float, preroll: float, cap: int = 1400) -> str:
    out, used = [], 0
    for l in lines:
        if l["end"] < lo or l["start"] > hi:
            continue
        s = f"[{l['start']:.1f}{' PRE' if l['start'] < preroll else ''}] {l['text']}"
        used += len(s)
        if used > cap:
            out.append("[...]")
            break
        out.append(s)
    return "\n".join(out) or "(no speech)"


def build_review(src: Path, pkg_dir: Path, tr: dict, metrics: dict, prep_doc: dict, preroll: float, cfg: dict | None,
                 clip_meta: dict) -> dict:
    """Write review_grid.jpg, review.txt and plan_draft.json into pkg_dir. -> small summary for the manifest. Never raises."""
    import json
    cfg = cfg or {}
    pkg_dir = Path(pkg_dir)
    words = prep_doc.get("words") or [{"start": float(w["start"]), "end": float(w["end"]), "text": str(w["text"])} for w in tr.get("words") or []]
    lines = prep_doc.get("lines") or []
    sug = prep_doc.get("suggested") or {}
    dur = float(metrics.get("duration") or prep_doc.get("duration") or 0.0)
    out: dict = {"ok": False}
    try:
        from .media import sample_frames
        frames, fps = sample_frames(src, fps=1.0, width=320)
        states = frame_states(frames, fps)
        lo = sug.get("setup_start", 0.0) if sug else 0.0
        hi = (sug.get("reaction_end", dur) + 1.0) if sug else dur
        black = state_runs(states, "black", fps, 1.0, lo, hi)
        menu = state_runs(states, "menu", fps, 2.0, lo, hi)
        nsfw = nsfw_hits(frames, fps)
        exclude = [{"start": a, "end": b, "kind": "black"} for a, b in black] + \
                  [{"start": a, "end": b, "kind": "menu"} for a, b in menu]
        # dead air inside the edit window (silence spans from metrics): informational, the box already trims dead air itself
        dead = [{"start": a, "end": b, "kind": "dead_air"} for a, b in (metrics.get("silence_spans") or [])
                if b > lo and a < hi and (b - a) >= 1.5]
        mutes = slur_mutes(words)
        title = str(clip_meta.get("title") or "")
        vod_title = str(clip_meta.get("vod_title") or "")
        transcript = str(tr.get("text") or "")
        story = late_story_hits(title, vod_title, transcript)
        credit = credit_info(cfg, str(clip_meta.get("channel") or ""))
        mr = metrics.get("music_ratio")
        vis = metrics.get("video") or {}
        risk = {
            "music_ratio": mr, "music_segments": metrics.get("music_segments") or [],
            "dark_ratio": vis.get("dark_ratio"), "black_runs": black, "menu_runs": menu,
            "cutscene_ratio": vis.get("cutscene_ratio"), "static_ratio": vis.get("static_ratio"),
            "late_story_keywords": story, "slur_count": len(mutes),
            "nsfw": {k: nsfw.get(k) for k in ("available", "exposed", "suggestive", "exposed_ratio", "suggestive_ratio")},
            "flags": [],
        }
        if mr:
            risk["flags"].append(f"music {mr:.0%} of source audio (box mutes music spans; final audio is re-checked)")
        if black:
            risk["flags"].append(f"black frames {black}")
        if menu:
            risk["flags"].append(f"menu/static screen {menu}")
        if (vis.get("cutscene_ratio") or 0) >= 0.4:
            risk["flags"].append(f"cutscene-like frames {vis['cutscene_ratio']:.0%}")
        if story:
            risk["flags"].append(f"late-story / ending keywords {story}: check this is not ending or spoiler footage")
        if mutes:
            risk["flags"].append(f"{len(mutes)} slur(s) will be muted")
        if nsfw.get("exposed"):
            risk["flags"].append(f"NUDITY detector: exposed at {nsfw['exposed']}s - blur or skip")
        elif nsfw.get("suggestive"):
            risk["flags"].append(f"suggestive frames at {nsfw['suggestive']}s (revealing clothing is fine, nudity is not)")
        wins = (prep_doc.get("narration") or {}).get("intro") or []
        nh = narrator_hint(sug, wins)
        slots = []
        if sug:
            slots = [{"anchor": "setup", "source_s": sug.get("setup_start"), "offset": 0.3, "dur": 2.0, "max_chars": 64,
                      "hint": "what the streamer is trying to do"},
                     {"anchor": "payoff", "source_s": sug.get("payoff_start"), "offset": 0.0, "dur": 1.6, "max_chars": 64,
                      "hint": "name what just happened"},
                     {"anchor": "reaction", "source_s": sug.get("payoff_peak"), "offset": 0.4, "dur": 2.2, "max_chars": 64,
                      "hint": "joke about the reaction"}]
        draft = {
            "version": 1, "style": "hypecut", "source": "github-prep",
            "top_line": "", "context_line": "",
            "beats": [{"anchor": s["anchor"], "offset": s["offset"], "dur": s["dur"], "text": "", "hint": s["hint"]} for s in slots]
                     or [{"anchor": a, "offset": 0.3, "dur": 2.0, "text": "", "hint": ""} for a in ("setup", "payoff", "reaction")],
            "end_card": {"rating": None, "verdict": "", "label": "HYPECUTS RATING"},
            "narrator": {"enabled": False, "intro": "", "outro": ""},
            "edit": {"exclude": [[e["start"], e["end"]] for e in exclude], "mute": [[m["start"], m["end"]] for m in mutes]},
            "title": "", "summary": "", "hashtags": [],
            "_gh": {"version": 1, "suggested": sug, "exclude": exclude + dead, "mute": mutes, "caption_slots": slots,
                    "narrator_hint": nh, "credit": credit, "risk": risk,
                    "applied_defaults": ["edit.exclude (black/menu runs in the edit window)", "edit.mute (slurs)"],
                    "preroll_seconds": round(float(preroll or 0.0), 2), "duration": round(dur, 2)},
        }
        (pkg_dir / "plan_draft.json").write_text(json.dumps(draft, indent=1, ensure_ascii=False), encoding="utf-8")
        times = pick_key_frames(sug, float(preroll or 0.0), dur)
        grid_ok = review_grid(src, times, pkg_dir / "review_grid.jpg", float(preroll or 0.0), sug)
        (pkg_dir / "review.txt").write_text(digest_text(clip_meta, tr, metrics, prep_doc, draft, times, grid_ok), encoding="utf-8")
        out = {"ok": True, "grid": grid_ok, "flags": len(risk["flags"]), "frames": len(times)}
    except Exception as e:
        log.warning("review prep degraded: %s", str(e)[:200])
        out["error"] = str(e)[:200]
    return out


def digest_text(meta: dict, tr: dict, m: dict, prep_doc: dict, draft: dict, times: list[float], grid_ok: bool) -> str:
    g = draft["_gh"]
    sug, risk, credit, nh = g["suggested"], g["risk"], g["credit"], g["narrator_hint"]
    pre = g["preroll_seconds"]
    loud = prep_doc.get("loudness") or {}
    rx = m.get("reaction") or {}
    L = []
    L.append(f"REVIEW {meta.get('slug')} | {credit.get('display_name') or meta.get('channel')} ({credit.get('status') or '?'}) | "
             f"clip title: {meta.get('title') or '-'} | stream: {meta.get('vod_title') or '-'}")
    L.append(f"duration {g['duration']}s (pre-roll {pre}s = footage BEFORE the clip) | words {len(tr.get('words') or [])} | "
             f"lang {tr.get('language')}")
    if sug:
        L.append(f"SUGGESTED setup {sug.get('setup_start')}s -> payoff {sug.get('payoff_start')}s (peak {sug.get('payoff_peak')}s) -> "
                 f"reaction ends {sug.get('reaction_end')}s [source seconds; the box analysis has the final say]")
    L.append(f"METRICS music {risk['music_ratio']} | peak/median x{rx.get('spike_ratio')} at {rx.get('peak_at')}s | tail silent "
             f"{rx.get('tail_silent_ratio')} | dark {risk['dark_ratio']} cutscene {risk['cutscene_ratio']} static {risk['static_ratio']} | "
             f"LUFS {loud.get('integrated_lufs')} speech {loud.get('speech_ratio')} wpm {loud.get('words_per_minute')}")
    nsfw = risk["nsfw"]
    L.append("NUDITY detector: " + ("not available" if not nsfw.get("available") else
             f"exposed {nsfw.get('exposed') or 'none'} | suggestive {nsfw.get('suggestive') or 'none'}"))
    L.append("FLAGS: " + ("; ".join(risk["flags"]) if risk["flags"] else "none"))
    ex = [f"{e['kind']} {e['start']}-{e['end']}s" for e in g["exclude"]]
    L.append("EXCLUDE (black/menu applied by default, dead_air informational): " + (", ".join(ex) or "none"))
    L.append("MUTE (slurs, applied by default): " + (", ".join(f"{x['start']}-{x['end']}s" for x in g["mute"]) or "none"))
    L.append(f"CREDIT overlay: {credit.get('overlay')} | description line: {credit.get('description_line') or '-'}"
             + (f" | NEVER write '{credit['never_say']}'" if credit.get("never_say") else "")
             + (f" | required caption terms {credit['required_caption']}" if credit.get("required_caption") else ""))
    L.append(f"NARRATOR budget: intro <= {nh['intro_max_words']} words (~{nh['intro_seconds']}s over the setup), outro <= {nh['outro_max_words']} words")
    lo = (sug.get("setup_start", 0) - 3) if sug else 0
    hi = (sug.get("reaction_end", g["duration"]) + 2) if sug else g["duration"]
    L.append(f"TRANSCRIPT {max(0, lo):.0f}s-{hi:.0f}s ([source s], PRE = pre-roll):")
    L.append(_transcript_block(prep_doc.get("lines") or [], lo, hi, pre))
    L.append(f"GRID review_grid.jpg: {len(times)} frames at {', '.join(f'{t:g}' for t in times)} s" if grid_ok else "GRID: not available")
    L.append("WRITE (creative fields only): top_line, context_line (<=64), captions (3-4 short lines: setup/payoff/reaction[/end]), "
             "narrator.intro/outro (+voice), summary, rating + verdict, hashtags. The box fills everything else.")
    return "\n".join(L) + "\n"
