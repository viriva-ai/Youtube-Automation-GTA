"""10 Dec 2026 widen: GQL clip rows, VOD chat-spike peaks, quality gates, energy score, queue keys."""
import numpy as np

from prefilter import gql, quality as QY, vodscan as VS, run as R, ready_queue as RQ


def test_clip_from_node_has_category_vod_and_offset():
    n = {"slug": "Abc-1", "title": "t", "viewCount": 12, "createdAt": "2026-12-08T04:04:41Z", "durationSeconds": 30,
         "videoOffsetSeconds": 120, "game": {"name": "Grand Theft Auto VI"}, "video": {"id": "77"},
         "broadcaster": {"login": "pilat"}, "language": "EN"}
    c = gql.clip_from_node(n, "pilat")
    assert c["url"] == "https://www.twitch.tv/pilat/clip/Abc-1" and c["game"] == "Grand Theft Auto VI"
    assert c["vod_id"] == "77" and c["vod_offset"] == 120.0 and c["_hydrated"] and c["source"] == "gql"


def test_gta_ranges_from_chapters_and_whole_vod():
    v = {"length": 26358, "game": "Just Chatting",
         "chapters": [(0, 10450, "Just Chatting"), (10450, 15908, "Grand Theft Auto VI")]}
    assert VS.gta_ranges(v) == [(10450.0, 26358.0)]
    assert VS.gta_ranges({"length": 900, "game": "Grand Theft Auto VI", "chapters": []}) == [(0.0, 900.0)]
    assert VS.gta_ranges({"length": 900, "game": "Fortnite", "chapters": []}) == []


def test_find_peaks_picks_spike_and_onset():
    series = {float(t): (1.0, 0.1) for t in range(0, 3000, 15)}
    for t in (1500, 1515, 1530):
        series[float(t)] = (6.0, 0.8)
    s = dict(VS.DEFAULTS)
    peaks = VS.find_peaks(series, s)
    assert peaks and peaks[0]["onset"] == 1500.0 and peaks[0]["ratio"] > 3


def test_scan_skips_moments_already_clipped(tmp_path):
    cfg = {"_base_dir": str(tmp_path), "vodscan": {"max_scan_seconds": 60, "workers": 2}}
    vod = {"id": "9", "title": "GTA", "length": 3000, "created": None, "game": "Grand Theft Auto VI",
           "recording": False, "chapters": []}

    def chat(vid, o):
        hot = 1500 <= o < 1545 or 2400 <= o < 2445
        return [(o + i * (15 / (60 if hot else 10)), "LMAO" if hot else "hi") for i in range(60 if hot else 10)]
    ch = [{"name": "pilat", "platform": "twitch", "url": "https://twitch.tv/pilat"}]
    known = [{"vod_id": "9", "vod_offset": 2410.0, "views": 50}]
    cands, notes = VS.scan(cfg, ch, known, vods_fn=lambda login, n: [vod], chat_fn=chat)
    starts = [c["clip_start"] for c in cands]
    assert notes["covered_by_clip"] == 1 and len(cands) == 1 and 1460 <= starts[0] <= 1500
    c = cands[0]
    assert c["kind"] == "vod_spike" and c["vod_offset"] == c["clip_start"] + 32 and c["title"] == ""
    # state remembers the tried moment: the next pass does not cut it again
    again, _ = VS.scan(cfg, ch, known, vods_fn=lambda login, n: [dict(vod, length=3000)], chat_fn=chat)
    assert again == []


def test_transcript_problems():
    q = QY.qsettings({})
    good = {"words": [{"text": w} for w in "bro what is he doing no way he just jumped off the roof".split()] * 3,
            "language": "en", "language_probability": 0.99, "avg_word_prob": 0.8}
    assert QY.transcript_problems(good, 30, ["en"], q) == []
    jap = {"words": [{"text": "ご視聴ありがとうございました"}] * 6, "language": "ja", "language_probability": 0.55,
           "avg_word_prob": 0.3}
    probs = QY.transcript_problems(jap, 44, ["es", "en"], q)
    assert any("barely any speech" in p for p in probs) and any("language" in p for p in probs)
    loop = {"words": [{"text": "gracias"}] * 30, "language": "es", "language_probability": 0.9, "avg_word_prob": 0.7}
    assert any("looped" in p for p in QY.transcript_problems(loop, 30, ["es"], q))


def test_visual_repeat_matches_same_scene_only():
    rng = np.random.default_rng(1)
    scene = rng.integers(0, 255, (20, 90, 160, 3), dtype=np.uint8)
    other = rng.integers(0, 255, (20, 90, 160, 3), dtype=np.uint8)
    a, b = QY.dhash_frames(scene), QY.dhash_frames(other)
    hist = [{"channel": "rubius", "vhash": a, "slug": "old", "at": 1e12}]
    q = QY.qsettings({})
    assert QY.find_visual_repeat(hist, "rubius", a, q)[0] is not None
    assert QY.find_visual_repeat(hist, "rubius", b, q)[0] is None
    assert QY.find_visual_repeat(hist, "auronplay", a, q)[0] is None


def test_energy_orders_loud_busy_clip_above_flat_one():
    busy = {"reaction": {"spike_ratio": 12, "burst_ratio": 0.2, "peak_rms": 0.25},
            "silence": {"silent_ratio": 0.02}, "video": {"motion": 20, "static_ratio": 0.1, "cutscene_ratio": 0}}
    flat = {"reaction": {"spike_ratio": 1.6, "burst_ratio": 0.0, "peak_rms": 0.05},
            "silence": {"silent_ratio": 0.6}, "video": {"motion": 3, "static_ratio": 0.9, "cutscene_ratio": 0.5}}
    e1 = QY.energy_score(busy, words=90, clip_seconds=44, transcript="oh my god bro no way", views=5000, age_hours=5)
    e2 = QY.energy_score(flat, words=10, clip_seconds=44, transcript="", views=10, age_hours=200)
    assert e1["energy"] > 0.5 > 0.12 > e2["energy"]


def test_payload_and_queue_carry_kind_energy_and_score():
    c = {"slug": "vod9-1468", "channel": "pilat", "url": "https://www.twitch.tv/videos/9?t=0h24m28s", "title": "",
         "kind": "vod_spike", "vod_id": "9", "vod_offset": 1500.0, "energy": 0.8, "rank_score": 0.2,
         "chat": {"ratio": 4.0}, "vod_title": "GTA", "clip_start": 1468.0}
    p = R.payload_clip(c)
    assert p["kind"] == "vod_spike" and p["energy"] == 0.8 and p["score"] == round(0.7 * 0.8 + 0.3 * 0.2, 4)
    q, _, _ = RQ.add_entries([], [], [p])
    assert q[0]["kind"] == "vod_spike" and q[0]["energy"] == 0.8 and q[0]["clip_start"] == 1468.0
