"""Survivor payload forwards VOD id/offset so the editor can pull pre-roll context."""
from prefilter.run import payload_clip

CLIP = {"channel": "ishowspeed_yt", "url": "https://www.twitch.tv/ishowspeed/clip/AbcDef-123", "slug": "AbcDef-123",
        "title": "t", "duration": 30, "game": "Grand Theft Auto VI", "hype_score": 0.5, "flags": []}


def test_payload_includes_vod_info_from_lookup():
    calls = []

    def lookup(slug):
        calls.append(slug)
        return {"vod_id": "2932319814", "vod_offset": 1255.0}

    p = payload_clip(dict(CLIP), vod_lookup=lookup)
    assert p["vod_id"] == "2932319814" and p["vod_offset"] == 1255.0 and calls == ["AbcDef-123"]


def test_payload_survives_failed_lookup_and_non_twitch():
    assert payload_clip(dict(CLIP), vod_lookup=lambda s: None)["vod_id"] is None
    yt = dict(CLIP, url="https://youtube.com/shorts/x")
    assert payload_clip(yt, vod_lookup=lambda s: {"vod_id": "1", "vod_offset": 1})["vod_id"] is None


def test_existing_vod_info_is_kept_without_lookup():
    p = payload_clip(dict(CLIP, vod_id="7", vod_offset=3.0), vod_lookup=lambda s: 1 / 0)
    assert p["vod_id"] == "7" and p["vod_offset"] == 3.0
