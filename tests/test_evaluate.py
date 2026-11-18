"""Scoring of tools/evaluate.py (exact rate, CER, duplicates, misses)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import evaluate as E  # noqa: E402


def test_levenshtein():
    assert E.lev("TN48BK2144", "TN48BK2144") == 0
    assert E.lev("TN48BK2144", "TN48BK2114") == 1
    assert E.lev("TN48BK2144", "TN48K2144") == 1
    assert E.lev("", "ABC") == 3


def test_parse_time():
    assert E.parse_time("01:30") == 90
    assert E.parse_time("") is None


def test_score_counts_exact_wrong_duplicates_missed_false():
    truth = [dict(plate="TN48BK2144", t=10), dict(plate="TN45CB9195", t=60),
             dict(plate="TN20CJ5848", t=120)]
    records = [
        dict(plate="TN48BK2144", t=11),     # exact
        dict(plate="TN48BK2114", t=12),     # duplicate with one wrong character
        dict(plate="TN45CB9191", t=61),     # wrong (1 char)
        dict(plate="KA01AB1234", t=200),    # false
    ]
    s = E.score(truth, records)
    assert s["exact_n"] == 1
    assert s["missed"] == 1
    assert s["false"] == 1
    assert s["wrong"] == 2
    assert s["extra"] == 1
    assert abs(s["cer"] - (0 + 0.1 + 1.0) / 3) < 1e-9


def test_time_window_separates_two_visits_of_the_same_plate():
    truth = [dict(plate="TN48BK2144", t=10), dict(plate="TN48BK2144", t=600)]
    s = E.score(truth, [dict(plate="TN48BK2144", t=12), dict(plate="TN48BK2144", t=605)])
    assert s["exact_n"] == 2 and s["extra"] == 0


def test_per_frame_baseline_dedupes_identical_text_for_10_s():
    reads = [dict(text="TN48BK2144", pos=p, track=1, conf=90) for p in (0, 1, 2, 15)]
    assert len(E.records_per_frame(reads)) == 2
    assert len(E.records_best_read(reads)) == 1
