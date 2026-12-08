import json
import time

from prefilter import ready_queue as RQ


def clip(slug, score):
    return {"slug": slug, "channel": "rubius", "url": f"https://www.twitch.tv/rubius/clip/{slug}", "score": score,
            "package": {"release": f"pkg-{slug}-1", "url": "u"}}


def test_add_expire_cap_and_consumed():
    now = time.time()
    old = dict(clip("old", 0.9), queued_at=RQ.iso(now - 49 * 3600))
    keep = dict(clip("keep", 0.2), queued_at=RQ.iso(now - 3600))
    done = dict(clip("done", 0.8), queued_at=RQ.iso(now - 60))
    q, removed, st = RQ.add_entries([old, keep, done], [{"slug": "done"}], [clip("new", 0.5), clip("keep", 0.1)],
                                    now=now, max_entries=30)
    assert [e["slug"] for e in q] == ["new", "keep"]
    assert [e["slug"] for e in removed] == ["old"] and st["expired"] == 1 and st["already_consumed"] == 1
    assert q[0]["queued_at"] == RQ.iso(now) and q[0]["package"]["release"] == "pkg-new-1"
    # cap keeps highest scores
    many = [dict(clip(f"c{i}", i / 100), queued_at=RQ.iso(now)) for i in range(35)]
    q2, rem2, st2 = RQ.add_entries(many, [], [], now=now, max_entries=30)
    assert len(q2) == 30 and st2["capped"] == 5 and min(RQ.score(e) for e in q2) > max(RQ.score(e) for e in rem2)
    assert RQ.release_tags(rem2) == [e["package"]["release"] for e in rem2]


def test_run_writes_queue_and_never_calls_webhook_by_default(tmp_path, monkeypatch):
    from prefilter import run as R
    called = []
    monkeypatch.setattr(R, "post_survivors", lambda p: called.append(p) or {"status": 200})
    monkeypatch.setattr(R.D, "search_channel", lambda *a, **k: [])
    monkeypatch.setattr(R, "permitted_channels", lambda cfg, only: [])
    cfg = {"_base_dir": str(tmp_path), "deliver": "queue"}
    rep = R.run_prefilter(cfg, update_state=True, notify=True)
    assert called == [] and rep["notify"]["skipped"].startswith("deliver=queue")
    assert (tmp_path / "state" / "ready_queue.json").exists()
    cfg["deliver"] = "webhook"
    R.run_prefilter(cfg, update_state=True, notify=True)
    assert called == []      # no survivors -> still nothing posted
