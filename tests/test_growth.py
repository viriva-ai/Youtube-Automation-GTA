import json
from datetime import datetime, timedelta, timezone

from growth import analyze as A
from growth import guardrails as G
from growth import parse as P
from growth import cli as CLI

NOW = datetime(2026, 12, 5, 6, 0, tzinfo=timezone.utc)


def test_parse_counts_and_age():
    assert P.parse_count("390,773 views") == 390773
    assert P.parse_count("1.2M views") == 1_200_000
    assert P.parse_count("No views") == 0
    assert P.parse_count("1 view") == 1
    assert P.parse_duration("0:15") == 15 and P.parse_duration("1:02:03") == 3723 and P.parse_duration("LIVE") is None
    assert P.parse_age_hours("7h ago") == (7.0, True)
    assert P.parse_age_hours("Streamed 2 hours ago") == (2.0, True)
    assert P.parse_age_hours("3 days ago") == (72.0, False)
    assert P.parse_age_hours("2 weeks ago") == (336.0, False)
    assert P.parse_age_hours("no idea") == (None, False)


def test_parse_search_html():
    data = {"a": [{"videoRenderer": {"videoId": "abc", "title": {"runs": [{"text": "Speed jail"}]},
                                      "ownerText": {"runs": [{"text": "Chan"}]},
                                      "viewCountText": {"simpleText": "1,200 views"}, "lengthText": {"simpleText": "0:22"},
                                      "publishedTimeText": {"simpleText": "5 hours ago"}}}]}
    html = f"<script>var ytInitialData = {json.dumps(data)};</script>"
    rows = P.parse_search_html(html)
    assert rows == [{"id": "abc", "title": "Speed jail", "channel": "Chan", "views": 1200, "duration_s": 22,
                     "age_hours": 5.0, "age_precise": True, "live": False}]
    assert P.parse_search_html("<html></html>") == []


def test_ypp_progress_math():
    ch = {}
    out = A.ypp_progress(ch, views_90d=4_000, subs=4, shorts_per_day=1.0, days_active=10)
    t0, t1 = out["tiers"]
    assert t0["subs_target"] == 500 and t0["shorts_views_target_90d"] == 3_000_000
    assert t1["subs_target"] == 1000 and t1["shorts_views_target_90d"] == 10_000_000
    assert t0["views_per_day_needed"] == 33333 and t1["views_per_day_needed"] == 111111
    assert t0["views_per_day_now"] == 400.0           # 4000 views over 10 active days
    assert t0["rate_multiple_needed"] == round(33333.33 / 400, 1)
    assert t0["avg_views_per_short_needed"] == 33333 and t0["subs_missing"] == 496


def test_guardrails_block_bad_text_and_tags():
    assert not G.text_ok("GTA 6 leaked ending explained")
    assert not G.text_ok("You won't believe this GTA 6 clip")
    assert not G.text_ok("GTA 6 topless glitch")
    assert G.text_ok("Rubius found the fire truck hose can shove cars")
    assert not G.tag_ok("#fyp") and not G.tag_ok("#viral") and not G.tag_ok("#GTA6Leaks") and not G.tag_ok("#nude")
    assert G.tag_ok("#GTA6")


def vid(i, title, views, age_h, dur=30, pub_hour_ist=None):
    v = {"id": f"v{i}", "title": title, "views": views, "age_hours": age_h, "duration_s": dur, "live": False}
    if pub_hour_ist is not None:
        pub = NOW.replace(hour=0, minute=0) + timedelta(hours=pub_hour_ist - 5.5) - timedelta(days=1)
        v["est_publish_utc"] = pub.strftime("%Y-%m-%dT%H:%M:%SZ")
        v["hour_precise"] = True
    return v


def test_hashtags_are_relevant_and_not_stuffed():
    vids = [vid(i, f"Clip {i} #GTA6 #Shorts #fyp #viral #Gaming #Nude #Asmongold", 1000 * (i + 1), 10) for i in range(6)]
    tags = A.recommended_hashtags(A.hashtag_scores(vids))
    assert tags[0] == "#GTA6" and 4 <= len(tags) <= 8
    low = [t.lower() for t in tags]
    for bad in ("#fyp", "#viral", "#nude", "#asmongold"):
        assert bad not in low
    assert "#Shorts" in tags and len(set(low)) == len(low)


def test_keywords_exclude_leaks_and_stopwords():
    vids = [vid(i, "Rubius fire truck hose chaos", 500 * (i + 1), 12) for i in range(4)]
    vids += [vid(10 + i, "Rubius fire truck leaked ending explained", 90_000, 12) for i in range(4)]
    kws = [k["keyword"] for k in A.keyword_scores(vids)]
    assert "truck" in kws and "hose" in kws
    assert "leaked" not in kws and "ending" not in kws and "gta" not in kws


def test_best_windows_follow_data_and_fall_back_to_prior():
    # strong market signal: videos published 21-22h IST get far more views
    vids = []
    for i in range(80):
        h = 21 if i % 2 else 9
        vids.append(vid(i, f"t{i}", 50_000 if h == 21 else 100, 10, pub_hour_ist=h))
    mk, n = A.market_hour_curve(vids)
    assert n == 80
    score, meta = A.blend_hours(mk, n, {}, 0)
    wins = A.best_windows(score)
    assert any(w["start_hour"] in (20, 21, 22) or w["end_hour"] in (22, 23) for w in wins[:1])
    assert meta["confidence"] in ("medium", "high", "low")
    # no data at all -> prior windows (evening/late-night IST), never an empty list
    score0, meta0 = A.blend_hours({}, 0, {}, 0)
    w0 = A.best_windows(score0)
    assert len(w0) == 3 and meta0["confidence"] == "low" and meta0["weights"]["prior"] == 1.0


def test_windows_do_not_overlap_and_wrap_midnight():
    score = {h: 0.1 for h in range(24)}
    score.update({23: 1.0, 0: 1.0, 1: 0.9, 12: 0.8, 13: 0.8})
    w = A.best_windows(score, width=2, top=2)
    assert w[0]["label"] == "23:00-01:00 IST" or w[0]["start_hour"] in (23, 0)
    hrs = [set((x["start_hour"] + i) % 24 for i in range(2)) for x in w]
    assert not (hrs[0] & hrs[1])


def test_title_patterns_lift():
    top = [vid(i, f"Streamer did a thing… then this happened {i}", 90_000, 10) for i in range(6)]
    rest = [vid(10 + i, f"Plain title number {i}", 50, 10) for i in range(10)]
    tp = A.title_patterns(top + rest)
    st = {s["style"]: s for s in tp["styles"]}
    assert st["action_then_twist"]["lift"] > 1.5
    assert A.title_patterns(top[:3])["styles"] == []         # too small a sample


def test_our_performance_groups_and_normalises_streamer():
    posts = [{"youtube_id": "a", "uploaded_at": "2026-12-04T05:37:00Z", "channel": "ishowspeed_yt"},
             {"youtube_id": "b", "uploaded_at": "2026-12-04T17:21:00Z", "channel": "IShowSpeed"}]
    vids = [{"id": "a", "title": "Speed x… then y 💀 #IShowSpeed #GTA6", "views": 1000, "duration_s": 22},
            {"id": "b", "title": "Speed z 💀 #IShowSpeed #GTA6", "views": 100, "duration_s": 25}]
    o = A.our_performance(vids, posts)
    assert o["by_streamer"]["ishowspeed"]["n"] == 2
    assert "11h IST" in o["by_hour_ist"] and "22h IST" in o["by_hour_ist"]
    assert o["by_length"]["21-30s"]["n"] == 2


def test_build_params_schema_and_no_secrets(tmp_path):
    market = [vid(i, f"Streamer clip {i} in GTA 6… then boom 💀 #GTA6 #Shorts", 1000 * (i + 1), 6 + i, pub_hour_ist=(i * 3) % 24)
              for i in range(30)]
    raw = {"handle": "@x", "channel_id": "UC1", "subscribers": 4, "subscribers_source": "t",
           "videos": [{"id": "a", "title": "Speed x #GTA6", "views": 10, "duration_s": 20, "upload_date": "20261201"}]}
    ch, rows = CLI.channel_block(raw, NOW, [])
    ours = A.our_performance([{"id": "a", "title": "Speed x", "views": 10, "duration_s": 20}], [])
    p = A.build_params(now=NOW, channel=ch, ours=ours, market_videos=market, history_videos=market, sources={})
    rec = p["recommendations"]
    for k in ("best_post_hours_ist", "trending_keywords", "recommended_hashtags", "title_patterns", "target_length_s",
              "title_hook_max_chars", "guardrails"):
        assert k in rec
    assert 4 <= len(rec["recommended_hashtags"]) <= 8
    assert 40 <= rec["title_hook_max_chars"] <= 60
    blob = json.dumps(p).lower()
    for bad in ("refresh_token", "client_secret", "api_key", "token"):
        assert bad not in blob
    assert p["channel"]["ypp"]["tiers"][0]["subs_missing"] == 496


def test_merge_history_accumulates_and_prunes():
    h = {"videos": {"old": {"first_seen": "2026-01-01T00:00:00Z", "last_seen": "2026-01-01T00:00:00Z", "title": "x",
                           "duration_s": 20, "views": 1, "est_publish_utc": "2026-01-01T00:00:00Z", "hour_precise": True}}}
    v = vid(1, "fresh", 500, 3, pub_hour_ist=10)
    out = CLI.merge_history(h, [v, {**v, "id": "long", "duration_s": 600}], NOW)
    assert set(h["videos"]) == {"v1"}                    # old pruned, >90 s video never stored
    assert out[0]["id"] == "v1" and out[0]["age_hours"] > 0
    # seen again with more views: first_seen and precise publish time are kept
    first = h["videos"]["v1"]["first_seen"]
    CLI.merge_history(h, [{**v, "views": 900, "est_publish_utc": None, "hour_precise": False}], NOW + timedelta(hours=1))
    assert h["videos"]["v1"]["first_seen"] == first and h["videos"]["v1"]["views"] == 900
    assert h["videos"]["v1"]["est_publish_utc"] and h["videos"]["v1"]["hour_precise"]


def test_api_enrich_optional_and_graceful(monkeypatch):
    from growth import collect as C
    assert C.api_enrich({}, [], "") == {"used": False}
    calls = []

    def fake(path, key, **kw):
        calls.append(path)
        if path == "channels":
            return {"items": [{"statistics": {"subscriberCount": "12", "viewCount": "999", "videoCount": "5"}}]}
        return {"items": [{"id": "v1", "snippet": {"publishedAt": "2026-12-05T01:00:00Z"},
                           "statistics": {"viewCount": "77"}, "contentDetails": {"duration": "PT0M25S"}}]}
    monkeypatch.setattr(C, "api_get", fake)
    ch, m = {}, [{"id": "v1"}]
    info = C.api_enrich(ch, m, "KEY")
    assert info["used"] and ch["subscribers"] == 12 and m[0]["duration_s"] == 25 and m[0]["views"] == 77
    assert m[0]["hour_precise"] and calls == ["channels", "videos"]
    monkeypatch.setattr(C, "api_get", lambda *a, **k: None)
    assert C.api_enrich({}, [{"id": "z"}], "KEY")["used"] is False


def test_run_refuses_to_overwrite_with_nothing(tmp_path):
    import pytest
    out = tmp_path / "g.json"
    out.write_text("{}")
    with pytest.raises(SystemExit):
        CLI.run(out, tmp_path / "h.json", tmp_path / "p.json", now=NOW, market=[], own={"videos": []})
    assert out.read_text() == "{}"


def test_own_cache_fills_gaps_when_ytdlp_is_blocked():
    hist = {"videos": {}}
    ok = {"subscribers": 4, "videos": [{"id": "a", "upload_date": "20261201", "duration_s": 20, "views": 5}]}
    assert CLI.apply_own_cache(hist, ok, NOW) == []
    blocked = {"subscribers": None, "videos": [{"id": "a", "upload_date": None, "duration_s": None, "views": 7}]}
    used = CLI.apply_own_cache(hist, blocked, NOW)
    assert blocked["subscribers"] == 4 and blocked["videos"][0]["upload_date"] == "20261201"
    assert "subscribers" in used and "upload_date:a" in used and "last known" in blocked["subscribers_source"]


def test_own_cache_uses_first_seen_date_for_brand_new_videos():
    hist = {"videos": {}}
    raw = {"subscribers": 4, "videos": [{"id": "n", "upload_date": None, "duration_s": None, "views": 1}]}
    used = CLI.apply_own_cache(hist, raw, NOW)
    assert raw["videos"][0]["upload_date"] == "20261205" and "upload_date_first_seen:n" in used


def test_own_cache_prefers_upload_log_over_first_seen():
    hist = {"videos": {}}
    raw = {"subscribers": 4, "videos": [{"id": "n", "upload_date": None, "duration_s": None, "views": 1}]}
    used = CLI.apply_own_cache(hist, raw, NOW, [{"youtube_id": "n", "uploaded_at": "2026-12-01T10:00:00Z"}])
    assert raw["videos"][0]["upload_date"] == "20261201" and "upload_date_from_log:n" in used
