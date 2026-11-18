"""Character-level voting per vehicle (src/gate_anpr/voting.py)."""

import pytest

import lpr
from gate_anpr.config import DEFAULTS
from gate_anpr.voting import PlateVote, layout_of, reading_weight


@pytest.fixture
def vote_cfg():
    return dict(DEFAULTS["vote"])


@pytest.fixture(autouse=True)
def home_state(monkeypatch):
    monkeypatch.setattr(lpr, "HOME_STATE", "TN")


def make(cfg, reads, known=None):
    v = PlateVote(cfg, known)
    for text, conf, q in reads:
        v.add(text, conf, q)
    return v


def test_layout():
    assert layout_of("TN48BK2144") == "LLDDLLDDDD"
    assert layout_of("22BH1234AB") == "DDLLDDDDLL"


def test_weight_prefers_confident_sharp_reads():
    assert reading_weight(95, 0.9) > 3 * reading_weight(55, 0.2)


def test_character_vote_fixes_one_bad_character_per_read(vote_cfg):
    # Every reading has ONE wrong character, in a different place; the
    # vote rebuilds the true plate that no single frame read.
    v = make(vote_cfg, [
        ("TN48BK2194", 90, 0.8),
        ("TN48BK7144", 90, 0.8),
        ("TN43BK2144", 90, 0.8),
        ("TN48BX2144", 90, 0.8),
    ])
    res = v.result()
    assert res.plate == "TN48BK2144"


def test_quality_outweighs_count(vote_cfg):
    v = make(vote_cfg, [
        ("TN48BK2144", 97, 1.0),
        ("TN48BK2144", 96, 1.0),
        ("TN48BK2114", 55, 0.1),
        ("TN48BK2114", 55, 0.1),
        ("TN48BK2114", 55, 0.1),
    ])
    assert v.result().plate == "TN48BK2144"


def test_state_code_is_voted_as_one_unit(vote_cfg):
    # Covered first letter: TN read as MH / DL / GJ. Per-letter voting could
    # build a code nobody read; the unit vote (+ home-state prior) keeps TN.
    v = make(vote_cfg, [
        ("TN72BB6554", 95, 0.9),
        ("TN72BB6554", 96, 0.9),
        ("MH72BB6554", 97, 0.9),
        ("DL72BB6554", 93, 0.9),
        ("TN72BB6554", 99, 0.9),
    ])
    res = v.result()
    assert res.plate == "TN72BB6554"
    assert res.plate[:2] in lpr.VALID_STATE_CODES


def test_not_confident_with_too_few_reads(vote_cfg):
    vote_cfg.update(min_support=3, final_min_support=2)
    v = make(vote_cfg, [("TN48BK2144", 99, 1.0), ("TN48BK2144", 99, 1.0)])
    assert not v.result().confident                 # provisional needs 3 here
    assert v.result(final=True).confident           # final needs 2


def test_one_read_is_never_enough(vote_cfg):
    v = make(vote_cfg, [("TN48BK2144", 100, 1.0)])
    assert not v.result().confident
    assert not v.result(final=True).confident


def test_confident_with_agreeing_reads(vote_cfg):
    v = make(vote_cfg, [("TN48BK2144", 92, 0.8)] * 3)
    res = v.result()
    assert res.confident and res.support == 3 and res.exact == 3
    assert res.confidence == pytest.approx(92, abs=0.5)


def test_split_vote_is_not_confident(vote_cfg):
    v = make(vote_cfg, [
        ("TN48BK2144", 90, 0.8), ("TN48BK2113", 90, 0.8),
        ("TN48BK2144", 90, 0.8), ("TN48BK2113", 90, 0.8),
    ])
    res = v.result()
    assert res.agreement <= 0.55
    assert not res.confident


def test_low_confidence_reads_are_not_confident(vote_cfg):
    v = make(vote_cfg, [("TN48BK2144", 60, 0.8)] * 5)
    assert not v.result().confident


def test_minority_layout_does_not_break_vote(vote_cfg):
    v = make(vote_cfg, [
        ("TN48W9259", 95, 0.9), ("TN48W9259", 94, 0.9), ("TN48W9259", 96, 0.9),
        ("TN48BW9259", 70, 0.3),
    ])
    assert v.result().plate == "TN48W9259"


def test_bh_series(vote_cfg):
    v = make(vote_cfg, [("22BH1234AB", 95, 0.9)] * 3)
    res = v.result()
    assert res.plate == "22BH1234AB" and res.confident


def test_known_plate_snap(vote_cfg):
    v = make(vote_cfg, [("TN48BK2174", 90, 0.8)] * 2 + [("TN48BK2144", 90, 0.8)],
             known={"TN48BK2144", "TN48W9259"})
    assert v.result().plate == "TN48BK2144"


def test_reading_cap_drops_the_weakest(vote_cfg):
    v = PlateVote(vote_cfg, max_readings=3)
    v.add("TN48BK2144", 99, 1.0)
    v.add("TN48BK2144", 99, 1.0)
    v.add("TN48BK2144", 99, 1.0)
    v.add("TN48BK2114", 40, 0.0)
    assert len(v) == 3
    assert all(r.text == "TN48BK2144" for r in v.readings)
