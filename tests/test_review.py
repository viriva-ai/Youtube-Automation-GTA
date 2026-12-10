import json
import numpy as np
from prefilter import review as RV


def test_slur_mutes_merge_and_pad():
    words = [{"start": 1.0, "end": 1.3, "text": "hello"}, {"start": 2.0, "end": 2.4, "text": "nigga"},
             {"start": 2.42, "end": 2.8, "text": "faggot,"}, {"start": 5, "end": 5.2, "text": "assist"}]
    m = RV.slur_mutes(words)
    assert len(m) == 1 and m[0]["start"] == 1.95 and m[0]["end"] == 2.85


def test_no_false_positive_on_clean_words():
    clean = [{"start": 0, "end": .2, "text": t} for t in ("Spicy", "Dickens", "Niagara", "tranquil", "kicker", "snigger", "assist")]
    assert RV.slur_mutes(clean) == []


def test_late_story_keywords():
    assert RV.late_story_hits("GTA 6 final mission ending", "") != []
    assert RV.late_story_hits("trunk challenge", "funny stream") == []


def test_frame_states_black_and_menu():
    f = np.zeros((6, 90, 160, 3), np.uint8)
    f[2:] = 120
    st = RV.frame_states(f, 1.0)
    assert st[0]["black"] and not st[3]["black"]
    runs = RV.state_runs(st, "black", 1.0, 1.0, 0, 10)
    assert runs and runs[0][0] == 0.0


def test_pick_key_frames_bounds():
    sug = {"setup_start": 11.1, "payoff_start": 17.1, "payoff_peak": 17.75, "reaction_end": 27.1}
    t = RV.pick_key_frames(sug, 13.97, 46.8)
    assert 10 <= len(t) <= 16 and t == sorted(t) and all(0 < x < 46.8 for x in t)
    assert any(abs(x - 17.7) < 1 for x in t)
    assert RV.pick_key_frames({}, 0, 0) == []


def test_narrator_hint_budget():
    h = RV.narrator_hint({"setup_start": 5, "payoff_start": 10}, [{"start": 5.2, "end": 8.0}])
    assert 0 < h["intro_max_words"] <= 12


def test_credit_info_unknown():
    assert RV.credit_info({}, "nobody")["known"] is False


def test_build_review_degrades(tmp_path):
    out = RV.build_review(tmp_path / "missing.mp4", tmp_path, {"words": []}, {}, {}, 0.0, {}, {"slug": "x"})
    assert out["ok"] is False
