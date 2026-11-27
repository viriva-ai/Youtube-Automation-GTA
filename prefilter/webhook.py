"""Sign and POST survivor payloads. GitHub-style X-Hub-Signature-256."""
from __future__ import annotations
import hashlib
import hmac
import json
import logging
import os
import urllib.error
import urllib.request

log = logging.getLogger("prefilter.webhook")

SIGNATURE_HEADER = "X-Hub-Signature-256"


def dumps_body(payload: dict) -> bytes:
    """Canonical JSON body the HMAC is computed over (compact UTF-8)."""
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def sign_body(body: bytes, secret: str) -> str:
    digest = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def verify_signature(body: bytes, header: str, secret: str) -> bool:
    """True if header is sha256=<hex> matching HMAC-SHA256 of body."""
    if not header or not secret:
        return False
    value = header.strip()
    if value.lower().startswith("sha256="):
        value = value.split("=", 1)[1]
    expected = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, value)


def post_survivors(payload: dict, url: str | None = None, secret: str | None = None,
                   timeout: float = 30) -> dict:
    """POST {clips:[...]} only. Caller must skip empty lists. Raises on HTTP errors."""
    clips = payload.get("clips") or []
    if not clips:
        return {"skipped": "no survivors"}
    url = url or os.environ.get("HYPECUTS_WEBHOOK_URL") or ""
    secret = secret if secret is not None else os.environ.get("HYPECUTS_WEBHOOK_SECRET") or ""
    if not url or not secret:
        raise RuntimeError("HYPECUTS_WEBHOOK_URL and HYPECUTS_WEBHOOK_SECRET are required to notify")
    body = dumps_body({"clips": clips})
    headers = {
        "Content-Type": "application/json",
        SIGNATURE_HEADER: sign_body(body, secret),
        "User-Agent": "hypecuts-prefilter",
    }
    req = urllib.request.Request(url, data=body, method="POST", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            return {"status": resp.status, "body": raw[:500].decode("utf-8", "replace")}
    except urllib.error.HTTPError as e:
        err = e.read()[:500].decode("utf-8", "replace")
        raise RuntimeError(f"webhook HTTP {e.code}: {err}") from e
