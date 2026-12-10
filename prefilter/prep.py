"""Per-survivor prep package: stitched source (pre-roll + clip), word-level transcript, contact sheets, audio metrics.

Built on the GitHub runner so the editor (Grok Bot) only has to judge, not download/transcribe/extract frames.
Published as an asset of a DRAFT release (private to repo collaborators, the repo itself is public), pruned after a few days.
"""
from __future__ import annotations
import calendar
import hashlib
import json
import logging
import os
import subprocess
import tarfile
import time
from pathlib import Path

import numpy as np

log = logging.getLogger("prefilter.prep")

DEFAULTS = {"enabled": False, "whisper_model": "base", "sheet_cols": 4, "sheet_rows": 5, "sheet_width": 360,
            "repo": "viriva-ai/Youtube-Automation-GTA", "keep_days": 3, "publish": True}
TAG_PREFIX = "pkg-"
KEEP_FILES = {"source.mp4", "transcript.json", "transcript.txt", "metrics.json", "preroll.json", "manifest.json", "prep.json",
              "plan_draft.json", "review_grid.jpg", "review.txt"}


def settings(cfg: dict) -> dict:
    s = dict(DEFAULTS)
    s.update(cfg.get("prep") or {})
    return s


# ---------------------------------------------------------------- transcript
_MODELS: dict = {}


def transcribe(path: Path, model_size: str = "base", language: str | None = None) -> dict:
    """faster-whisper (CPU, int8) -> {words:[{start,end,text}], text, language, model}. Same settings as the box."""
    from faster_whisper import WhisperModel
    from .media import load_audio_16k
    if model_size not in _MODELS:
        _MODELS[model_size] = WhisperModel(model_size, device="cpu", compute_type="int8")
    segs, info = _MODELS[model_size].transcribe(load_audio_16k(path), word_timestamps=True, vad_filter=True,
                                                language=language, beam_size=1, condition_on_previous_text=False)
    words, text, probs = [], [], []
    for s in segs:
        text.append(s.text.strip())
        for w in s.words or []:
            t = w.word.strip()
            if t:
                words.append({"start": round(float(w.start), 2), "end": round(float(w.end), 2), "text": t})
                if getattr(w, "probability", None) is not None:
                    probs.append(float(w.probability))
    lp = getattr(info, "language_probability", None)
    return {"words": words, "text": " ".join(text), "language": getattr(info, "language", None), "model": model_size,
            "language_probability": round(float(lp), 3) if lp is not None else None,
            "avg_word_prob": round(sum(probs) / len(probs), 3) if probs else None}


# ---------------------------------------------------------------- contact sheets
def contact_sheets(path: Path, out_dir: Path, preroll_seconds: float = 0.0, cols: int = 4, rows: int = 5,
                   width: int = 360) -> list[str]:
    """1 frame/s, tiled cols x rows per sheet, each tile stamped with its time (pre-roll tiles tagged PRE)."""
    import cv2
    from .media import sample_frames
    frames, _ = sample_frames(path, fps=1.0, width=width)
    out_dir.mkdir(parents=True, exist_ok=True)
    per = cols * rows
    names = []
    for si, i0 in enumerate(range(0, len(frames), per), 1):
        chunk = frames[i0:i0 + per]
        h, w = chunk.shape[1:3]
        canvas = np.zeros((rows * h, cols * w, 3), np.uint8)
        for k, fr in enumerate(chunk):
            t = i0 + k
            tile = np.ascontiguousarray(fr).copy()
            label = f"{t}s" + (" PRE" if t < preroll_seconds else "")
            cv2.rectangle(tile, (0, 0), (8 + 11 * len(label), 20), (0, 0, 0), -1)
            cv2.putText(tile, label, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 215, 255) if t < preroll_seconds else (255, 255, 255), 1, cv2.LINE_AA)
            r, c = divmod(k, cols)
            canvas[r * h:(r + 1) * h, c * w:(c + 1) * w] = tile
        name = f"sheet_{si:02d}.jpg"
        cv2.imwrite(str(out_dir / name), canvas, [cv2.IMWRITE_JPEG_QUALITY, 78])
        names.append(name)
    return names


# ---------------------------------------------------------------- metrics
def audio_metrics(path: Path, cfg: dict, preroll_seconds: float = 0.0) -> dict:
    from .media import load_audio_16k, media_duration, reaction_stats, scan_music, frame_screens
    fcfg = cfg.get("filters") or {}
    silent_rms = float(fcfg.get("silent_rms", 0.008))
    dur = media_duration(path)
    x = load_audio_16k(path)
    hop = 8000  # 0.5 s
    n = len(x) // hop
    r = np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(axis=1)) if n else np.zeros(0)
    db = [round(float(20 * np.log10(max(v, 1e-5))), 1) for v in r]
    spans, s0 = [], None
    for i, v in enumerate(list(r) + [1.0]):          # sentinel closes a trailing span
        if v < silent_rms and s0 is None:
            s0 = i * 0.5
        elif v >= silent_rms and s0 is not None:
            if i * 0.5 - s0 >= 1.0:
                spans.append([round(s0, 1), round(i * 0.5, 1)])
            s0 = None
    model = (cfg.get("models") or {}).get("yamnet")
    music = scan_music(path, model) if model else {"available": False}
    out = {
        "duration": round(dur, 2),
        "preroll_seconds": round(preroll_seconds, 2),
        "loudness_db_per_0.5s": db,
        "silence_spans": spans,
        "music_ratio": music.get("music_ratio"),
        "music_segments": music.get("segments", []),
        "reaction": reaction_stats(path),
    }
    vis = frame_screens(path)
    if vis.get("available"):
        out["video"] = {k: vis[k] for k in ("dark_ratio", "cutscene_ratio", "static_ratio", "tail_static_ratio",
                                           "menu_ratio", "mean_brightness") if k in vis}
    return out


# ---------------------------------------------------------------- package
def build_package(clip_meta: dict, pkg_dir: Path, source_info: dict, cfg: dict, out_tar: Path) -> dict:
    """pkg_dir already holds source.mp4 (+ source_clip.mp4) from preroll.build_source. -> manifest incl. summary metrics."""
    s = settings(cfg)
    src = pkg_dir / "source.mp4"
    pre = float(source_info.get("preroll_seconds") or 0.0)
    t0 = time.time()
    tr = None
    if (pkg_dir / "transcript.json").exists():          # already transcribed for the repeat check
        try:
            tr = json.loads((pkg_dir / "transcript.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            tr = None
    if not isinstance(tr, dict) or "words" not in tr:
        tr = transcribe(src, s["whisper_model"])
    (pkg_dir / "transcript.json").write_text(json.dumps(tr, ensure_ascii=False), encoding="utf-8")
    (pkg_dir / "transcript.txt").write_text(tr["text"], encoding="utf-8")
    sheets = contact_sheets(src, pkg_dir / "sheets", pre, int(s["sheet_cols"]), int(s["sheet_rows"]), int(s["sheet_width"]))
    m = audio_metrics(src, cfg, pre)
    (pkg_dir / "metrics.json").write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")
    preroll = {k: v for k, v in source_info.items() if k != "ok"}
    (pkg_dir / "preroll.json").write_text(json.dumps(preroll), encoding="utf-8")
    try:                                       # narration prep (speech gaps, setup/payoff suggestion, loudness); optional
        from .narration import build_prep
        prep_doc = build_prep(src, tr, m, pre, cfg, clip_meta.get("chat"), clip_meta.get("kind"))
        (pkg_dir / "prep.json").write_text(json.dumps(prep_doc, ensure_ascii=False), encoding="utf-8")
    except Exception as e:
        log.warning("prep.json skipped: %s", str(e)[:160])
        prep_doc = {}
    try:                                       # lean review: plan_draft.json + review_grid.jpg + review.txt (optional)
        from .review import build_review
        rv = build_review(src, pkg_dir, tr, m, prep_doc, pre, cfg, clip_meta)
    except Exception as e:
        log.warning("review prep skipped: %s", str(e)[:160])
        rv = {"ok": False}
    rx = m.get("reaction") or {}
    summary = {
        "duration": m["duration"], "preroll_seconds": pre, "words": len(tr["words"]), "language": tr["language"],
        "music_ratio": m.get("music_ratio"), "spike_ratio": rx.get("spike_ratio"), "peak_at": rx.get("peak_at"),
        "tail_silent_ratio": rx.get("tail_silent_ratio"), "sheets": len(sheets),
        "language_probability": tr.get("language_probability"), "avg_word_prob": tr.get("avg_word_prob"),
    }
    for k in ("energy", "kind", "chat"):
        if clip_meta.get(k) is not None:
            summary[k] = clip_meta[k]
    if rv.get("ok"):
        summary["review"] = {"frames": rv.get("frames"), "flags": rv.get("flags")}
    if prep_doc.get("suggested"):
        summary["narration"] = {k: prep_doc["suggested"].get(k) for k in ("setup_start", "payoff_start", "payoff_peak")}
    manifest = {"version": 1, "slug": clip_meta.get("slug"), "channel": clip_meta.get("channel"),
                "vod_id": clip_meta.get("vod_id"), "vod_offset": clip_meta.get("vod_offset"),
                "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "summary": summary,
                "prep_seconds": round(time.time() - t0, 1)}
    (pkg_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    with tarfile.open(out_tar, "w:gz", compresslevel=1) as tf:
        for p in sorted(pkg_dir.rglob("*")):
            rel = p.relative_to(pkg_dir)
            if p.is_file() and (rel.parts[0] == "sheets" or rel.name in KEEP_FILES):
                tf.add(p, arcname=str(rel))
    manifest["bytes"] = Path(out_tar).stat().st_size
    return manifest


# ---------------------------------------------------------------- publish (draft release asset)
def _gh(*args: str, check: bool = True) -> str:
    r = subprocess.run(["gh", *args], capture_output=True, text=True, timeout=300)
    if check and r.returncode != 0:
        raise RuntimeError(f"gh {' '.join(args[:3])} failed: {(r.stderr or r.stdout)[:300]}")
    return r.stdout


def asset_api_url(repo: str, asset_id: int | str) -> str:
    return f"https://api.github.com/repos/{repo}/releases/assets/{asset_id}"


def publish(tar: Path, slug: str, cfg: dict, summary: dict | None = None) -> dict:
    """Upload tar as the sole asset of a new DRAFT release. -> {url, release, name, bytes, sha256}."""
    s = settings(cfg)
    repo = os.environ.get("GITHUB_REPOSITORY") or s["repo"]
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in slug)[:60]
    tag = f"{TAG_PREFIX}{safe}-{int(time.time())}"
    notes = "HypeCuts prep package (auto-pruned). " + json.dumps(summary or {})[:300]
    _gh("release", "create", tag, str(tar), "--draft", "--title", tag, "--notes", notes, "-R", repo)
    rels = json.loads(_gh("api", f"repos/{repo}/releases?per_page=30"))
    rel = next((r for r in rels if r.get("tag_name") == tag), None)
    if not rel or not rel.get("assets"):
        raise RuntimeError("draft release created but asset not found")
    a = rel["assets"][0]
    sha = hashlib.sha256(Path(tar).read_bytes()).hexdigest()
    return {"url": asset_api_url(repo, a["id"]), "release": tag, "name": a["name"], "bytes": int(a.get("size") or 0),
            "sha256": sha}


def list_pkg_releases(cfg: dict) -> list[dict]:
    s = settings(cfg)
    repo = os.environ.get("GITHUB_REPOSITORY") or s["repo"]
    return [r for r in json.loads(_gh("api", f"repos/{repo}/releases?per_page=100"))
            if str(r.get("tag_name") or "").startswith(TAG_PREFIX)]


def delete_releases(cfg: dict, tags) -> int:
    """Delete the pkg-* draft releases with these tags. Best effort."""
    tags = set(tags)
    if not tags:
        return 0
    s = settings(cfg)
    repo = os.environ.get("GITHUB_REPOSITORY") or s["repo"]
    n = 0
    try:
        for r in list_pkg_releases(cfg):
            if r.get("tag_name") in tags:
                _gh("api", "-X", "DELETE", f"repos/{repo}/releases/{r['id']}")
                n += 1
    except Exception as e:
        log.warning("delete releases failed: %s", str(e)[:160])
    return n


def prune_releases(cfg: dict, now: float | None = None, protect=()) -> int:
    """Delete our pkg-* draft releases older than keep_days (never ones still waiting in the ready queue). Best effort."""
    s = settings(cfg)
    repo = os.environ.get("GITHUB_REPOSITORY") or s["repo"]
    cutoff = (now or time.time()) - float(s["keep_days"]) * 86400
    protect = set(protect)
    n = 0
    try:
        for r in list_pkg_releases(cfg):
            if r.get("tag_name") in protect:
                continue
            ts = calendar.timegm(time.strptime(r["created_at"], "%Y-%m-%dT%H:%M:%SZ"))
            if ts < cutoff:
                _gh("api", "-X", "DELETE", f"repos/{repo}/releases/{r['id']}")
                n += 1
    except Exception as e:
        log.warning("prune failed: %s", str(e)[:160])
    return n
