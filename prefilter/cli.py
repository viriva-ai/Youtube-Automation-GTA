"""CLI: python -m prefilter run|notify."""
from __future__ import annotations
import argparse
import json
import logging
import sys

from .config import load_config
from .run import run_prefilter
from .webhook import post_survivors


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="prefilter")
    ap.add_argument("-c", "--config", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="discover, filter, optionally notify")
    r.add_argument("--hours", type=float, default=None)
    r.add_argument("--channels", nargs="*", help="limit to these channel names")
    r.add_argument("--media-top", type=int, default=None, help="max clips to download and media-scan")
    r.add_argument("--no-media", action="store_true", help="metadata filters only (no download)")
    r.add_argument("--no-webhook", action="store_true", help="do not POST even if survivors exist")
    r.add_argument("--dry-run", action="store_true", help="do not update seen slugs and do not notify")
    r.add_argument("--work-dir", default=None)
    r.add_argument("--out", default="survivors.json")

    n = sub.add_parser("notify", help="POST an existing survivors JSON payload")
    n.add_argument("payload")

    pp = sub.add_parser("prep", help="build (and optionally publish) the prep package for one Twitch clip URL")
    pp.add_argument("--url", required=True)
    pp.add_argument("--out-dir", default="work/prep")
    pp.add_argument("--publish", action="store_true", help="upload as a draft-release asset")

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)

    if args.cmd == "run":
        notify = (not args.no_webhook) and (not args.dry_run)
        report = run_prefilter(
            cfg,
            hours=args.hours,
            only=args.channels,
            media_top=args.media_top,
            work_dir=args.work_dir,
            run_media=not args.no_media,
            update_state=not args.dry_run,
            notify=notify,
            out_path=args.out,
        )
        print(json.dumps({k: report[k] for k in ("hours", "generated_at", "counts", "clips", "notify", "queue",
                                                  "rejected_sample", "notes") if k in report},
                         indent=2, ensure_ascii=False, default=str))
        return 0
    if args.cmd == "prep":
        from pathlib import Path
        from . import discover as D
        from .run import _attach_package, _safe
        from . import preroll as PR, prep as PP
        out = Path(args.out_dir)
        slug = D.slug_from_url(args.url)
        import re as _re
        _m = _re.search(r"twitch\.tv/([^/]+)/clip/", args.url)
        c = {"url": args.url, "slug": slug, "clip_id": slug, "channel": (_m.group(1).lower() if _m else "")}
        info = D.clip_vod_info(slug) or {}
        c["vod_id"], c["vod_offset"] = info.get("vod_id"), info.get("vod_offset")
        clip = D.download_clip(args.url, out / _safe(slug) / "source.mp4")
        pkg_dir = out / _safe(slug) / "pkg"
        src = PR.build_source(cfg, clip, c["vod_id"], c["vod_offset"], pkg_dir)
        if not src["ok"]:
            print(json.dumps({"ok": False, "reason": src["reason"], "vod": info}))
            return 1
        _attach_package(c, pkg_dir, src, cfg, PP.settings(cfg), out, args.publish)
        print(json.dumps({"ok": True, "package": c["_package"], "metrics": c["_metrics"]}, indent=2))
        return 0
    if args.cmd == "notify":
        payload = json.loads(open(args.payload, encoding="utf-8").read())
        if not (payload.get("clips") or []):
            print(json.dumps({"skipped": "no survivors"}))
            return 0
        print(json.dumps(post_survivors(payload), indent=2))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
