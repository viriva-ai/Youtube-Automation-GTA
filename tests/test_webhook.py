"""Webhook signature and POST-only-when-survivors behaviour."""
from __future__ import annotations
import json
from prefilter.webhook import SIGNATURE_HEADER, dumps_body, post_survivors, sign_body, verify_signature


SECRET = "test-secret-value"


def test_signature_is_github_style_hmac():
    body = dumps_body({"clips": [{"slug": "abc", "channel": "rubius", "url": "https://example",
                                  "title": "t", "duration": 12, "game": "GTA 6", "score": 0.5, "flags": []}]})
    header = sign_body(body, SECRET)
    assert header.startswith("sha256=")
    assert len(header) == len("sha256=") + 64
    assert verify_signature(body, header, SECRET)
    assert verify_signature(body, header.split("=", 1)[1], SECRET)
    assert not verify_signature(body + b"x", header, SECRET)
    assert not verify_signature(body, header, "other")
    # pretty-printed body would not match the compact signature
    pretty = json.dumps({"clips": []}, indent=2).encode()
    assert not verify_signature(pretty, sign_body(dumps_body({"clips": []}), SECRET), SECRET)


def test_post_skips_empty_and_sends_signed_body(monkeypatch):
    assert post_survivors({"clips": []}) == {"skipped": "no survivors"}
    captured = {}

    class FakeResp:
        status = 200
        def read(self):
            return b"ok"
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=30):
        captured["url"] = req.full_url
        captured["body"] = req.data
        captured["headers"] = {k: req.headers[k] for k in req.headers}
        captured["method"] = req.get_method()
        return FakeResp()

    monkeypatch.setattr("prefilter.webhook.urllib.request.urlopen", fake_urlopen)
    payload = {"clips": [{"slug": "s", "channel": "c", "url": "u", "title": "t",
                          "duration": 11, "game": "GTA 6", "score": 0.2, "flags": []}]}
    out = post_survivors(payload, url="https://example.test/hook", secret=SECRET)
    assert out["status"] == 200
    assert captured["method"] == "POST"
    assert captured["body"] == dumps_body({"clips": payload["clips"]})
    headers = {k.lower(): v for k, v in captured["headers"].items()}
    assert headers["content-type"] == "application/json"
    assert SIGNATURE_HEADER.lower() in headers
    assert headers[SIGNATURE_HEADER.lower()] == sign_body(captured["body"], SECRET)
    assert "x-hypecuts-signature" not in headers
