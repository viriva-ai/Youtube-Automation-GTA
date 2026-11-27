"""Persistent set of already-seen clip slugs."""
from __future__ import annotations
import json
from datetime import datetime, timezone
from pathlib import Path


def load_seen(path: str | Path) -> set[str]:
    p = Path(path)
    if not p.exists():
        return set()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    slugs = data.get("slugs") if isinstance(data, dict) else data
    return {str(s) for s in (slugs or []) if s}


def save_seen(path: str | Path, slugs: set[str] | list[str]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted({str(s) for s in slugs if s})
    payload = {
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "slugs": ordered,
    }
    p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return p


def add_seen(path: str | Path, *slugs: str) -> set[str]:
    current = load_seen(path)
    current.update(s for s in slugs if s)
    save_seen(path, current)
    return current
