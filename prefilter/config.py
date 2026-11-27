"""Load the public pre-filter config (no upload credentials)."""
from __future__ import annotations
import os
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | os.PathLike | None = None) -> dict:
    p = Path(path) if path else ROOT / "config.yaml"
    with p.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base = p.resolve().parent
    cfg["_base_dir"] = str(base)
    for key in ("channels_file", "streamers_csv", "state_file"):
        val = cfg.get(key)
        if val and not Path(val).is_absolute():
            cfg[key] = str(base / val)
    yam = (cfg.get("models") or {}).get("yamnet")
    if yam and not Path(yam).is_absolute():
        cfg.setdefault("models", {})["yamnet"] = str(base / yam)
    return cfg
