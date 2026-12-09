import json
import time

from prefilter import discover as D
from prefilter import repeat as RP
from prefilter import run as R


def test_clip_category_not_gta_rejects_even_with_gta_title():
    s = {"min_duration": 10, "max_duration": 60, "min_views": 0}
    c = {"kind": "clip", "title": "VISITANDO A MIS HUERFANOS 🌴 GTA VI A 60 FPS", "game": "Just Chatting", "_hydrated": True}
    ok, why = D.passes_meta_filters(c, {}, s)
    assert not ok and "not GTA" in why
    assert not D.require_gta_after_hydrate(c)
    g = dict(c, game="Grand Theft Auto VI")
    assert D.passes_meta_filters(g, {}, s)[0]
    assert D.require_gta_after_hydrate(g)


def test_title_repeat_catches_var_variants():
    rc = RP.settings({})
    posted = [{"slug": "Peppy", "channel": "rubius", "title": "VAR", "at": time.time(), "kind": "posted"}]
    assert RP.find_title_repeat(posted, {"channel": "rubius", "title": "var"}, rc)
    assert RP.find_title_repeat(posted, {"channel": "rubius", "title": "POG VAR"}, rc)
    assert not RP.find_title_repeat(posted, {"channel": "auronplay", "title": "var"}, rc)
    assert not RP.find_title_repeat(posted, {"channel": "rubius", "title": "ENTROO"}, rc)
    # generic titles never match
    assert not RP.title_similar("lol", "lol")


def test_posted_history_feeds_vod_dedupe(tmp_path):
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "posted_moments.json").write_text(json.dumps({"moments": [
        {"slug": "Peppy", "channel": "rubius", "title": "VAR", "vod_id": "2952171696", "vod_offset": 9769,
         "at": time.time(), "kind": "posted"}]}))
    cfg = {"_base_dir": str(tmp_path), "dedupe": {"enabled": True, "state_file": "state/sent_moments.json"},
           "preroll": {"enabled": False}, "prep": {"enabled": False}}
    cands = [
        {"slug": "Joyous", "url": "https://www.twitch.tv/rubius/clip/Joyous", "channel": "rubius",
         "title": "intentando hacer un record mundial en GTA 6", "vod_id": "2952171696", "vod_offset": 9776.0},
        {"slug": "Litig", "url": "https://www.twitch.tv/rubius/clip/Litig", "channel": "rubius",
         "title": "var", "vod_id": "2952171696", "vod_offset": 19544.0},
        {"slug": "Fresh", "url": "https://www.twitch.tv/rubius/clip/Fresh", "channel": "rubius",
         "title": "FLAUTISMO", "vod_id": "2952171696", "vod_offset": 8845.0},
    ]
    rejected = []
    out = R._filter_and_prep(cands, cfg, 3, tmp_path, rejected, {}, update_state=False, publish=False)
    assert [c["slug"] for c in out] == ["Fresh"]
    assert any("duplicate" in r["_reject"] for r in rejected)
    assert any("repeat moment" in r["_reject"] for r in rejected)


def test_top_window_reservation_interleaves():
    ranked = [{"slug": f"f{i}", "views": 1} for i in range(6)] + \
             [{"slug": "t1", "views": 900, "window": "top"}, {"slug": "t2", "views": 500, "window": "top"}]
    s = {"top_window": {"enabled": True, "reserve": 2}}
    out, n = R.reserve_top_window(ranked, s)
    assert n == 2
    assert out[1]["slug"] == "t1" and out[3]["slug"] == "t2"
    assert sorted(c["slug"] for c in out) == sorted(c["slug"] for c in ranked)


def test_posted_history_not_written_into_sent_file(tmp_path):
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "posted_moments.json").write_text(json.dumps({"moments": [
        {"slug": "P", "channel": "rubius", "title": "VAR", "kind": "posted", "at": time.time()}]}))
    cfg = {"_base_dir": str(tmp_path), "dedupe": {"enabled": True, "state_file": "state/sent_moments.json"},
           "preroll": {"enabled": False}, "prep": {"enabled": False}}
    c = {"slug": "N", "url": "https://www.twitch.tv/rubius/clip/N", "channel": "rubius", "title": "FLAUTISMO",
         "vod_id": "1", "vod_offset": 5.0}
    R._filter_and_prep([c], cfg, 3, tmp_path, [], {}, update_state=True, publish=False)
    saved = json.loads((tmp_path / "state" / "sent_moments.json").read_text())
    assert [m["slug"] for m in saved["moments"]] == ["N"]
