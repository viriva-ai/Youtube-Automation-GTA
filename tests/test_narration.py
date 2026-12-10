"""Narration prep: speech gaps, setup/payoff suggestion, prep.json inside the package (deterministic, no network)."""
import json
import subprocess
from pathlib import Path

import numpy as np

from prefilter import narration as N
from prefilter import prep as PP


def _words(spec):
    return [{"start": a, "end": b, "text": t} for a, b, t in spec]


def _energy(n, hop, bursts):
    """-60 dB floor with loud spans [(a, b, db)]."""
    e = [-60.0] * n
    for a, b, db in bursts:
        for i in range(int(a / hop), int(b / hop)):
            e[i] = db
    return e


def test_spoken_lines_and_gaps():
    w = _words([(0.5, 0.9, "so"), (1.0, 1.4, "we're"), (1.5, 1.9, "here"), (4.0, 4.4, "wait"), (4.5, 5.0, "what")])
    lines = N.spoken_lines(w, 0.7)
    assert [l["text"] for l in lines] == ["so we're here", "wait what"]
    en = _energy(80, 0.1, [(4.0, 5.0, -20)])
    gaps = N.speech_gaps(w, 8.0, en, 0.1, 0.8)
    spans = [(g["start"], g["end"]) for g in gaps]
    assert (1.9, 4.0) in spans and (5.0, 8.0) in spans and all(g["dur"] >= 0.8 for g in gaps)
    assert all(g["speech_free"] for g in gaps)


def test_suggest_moment_finds_peak_and_setup_line():
    hop = 0.1
    w = _words([(2.0, 2.4, "okay"), (2.5, 3.0, "let's"), (3.1, 3.5, "try"), (3.6, 4.0, "this"), (9.0, 9.4, "no"), (9.5, 10.0, "way")])
    en = _energy(200, hop, [(2.0, 4.0, -30), (9.0, 12.0, -10), (12.0, 14.0, -22)])
    sug = N.suggest_moment(w, en, hop, 20.0, preroll=0.0)
    assert 8.5 <= sug["payoff_start"] <= 9.6
    assert 9.0 <= sug["payoff_peak"] <= 12.0
    assert sug["setup_start"] == 2.0                       # sentence start 3-8 s before the payoff
    assert sug["reaction_end"] > sug["payoff_peak"]
    wins = N.intro_windows(sug, N.speech_gaps(w, 20.0, en, hop), w)
    assert wins and all(sug["setup_start"] <= x["start"] < x["end"] <= sug["payoff_start"] for x in wins)


def test_suggest_ignores_preroll_peak_and_uses_chat_window():
    hop = 0.1
    en = _energy(300, hop, [(2.0, 3.0, -8), (20.0, 22.0, -14)])      # loud pre-roll noise vs the real moment
    sug = N.suggest_moment([], en, hop, 30.0, preroll=10.0)
    assert sug["payoff_start"] >= 19.0
    sug2 = N.suggest_moment([], en, hop, 30.0, preroll=0.0, chat_at=24.0)  # chat window 12..30 excludes the 2-3 s burst
    assert sug2["payoff_start"] >= 19.0


def test_suggest_needs_audio():
    assert N.suggest_moment([], [], 0.1, 5.0) == {}
    assert N.intro_windows({}, [], []) == []


def test_build_prep_end_to_end_and_package_keeps_it(tmp_path):
    sr = 16000
    t = np.arange(sr * 14) / sr
    x = 0.01 * np.sin(2 * np.pi * 220 * t)
    x[sr * 9: sr * 11] += 0.5 * np.sin(2 * np.pi * 440 * t[sr * 9: sr * 11])
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    wav = tmp_path / "source.wav"
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-f", "s16le", "-ar", str(sr), "-ac", "1", "-i", "-",
                    str(wav)], input=pcm.tobytes(), check=True)
    tr = {"words": _words([(1.0, 1.4, "alright"), (1.5, 1.9, "here"), (9.0, 9.4, "no"), (9.5, 9.9, "way")])}
    doc = N.build_prep(wav, tr, {"duration": 14.0}, 2.0)
    assert doc["version"] == 1 and doc["words"][0]["text"] == "alright"
    assert doc["loudness"]["integrated_lufs"] is not None and doc["loudness"]["words_per_minute"] > 0
    assert doc["speech_gaps"] and doc["suggested"]["payoff_start"] >= 8.0
    json.dumps(doc)                                                 # serialisable
    assert "prep.json" in PP.KEEP_FILES


def test_build_prep_degrades_without_audio(tmp_path):
    doc = N.build_prep(tmp_path / "missing.mp4", {"words": []}, {"duration": 5.0}, 0.0)
    assert doc["version"] == 1 and "error" in doc and doc["words"] == []
