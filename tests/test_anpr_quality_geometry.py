"""Crop quality gate (quality.py), zone/line/direction/stationary/speed
(geometry.py) and the latency percentiles (timing.py)."""

import cv2
import numpy as np
import pytest

from gate_anpr import geometry as G
from gate_anpr import quality as Q
from gate_anpr.config import DEFAULTS
from gate_anpr.timing import LatencyStats


def synthetic_plate(w=240, h=60, text="TN48BK2144", angle=0.0):
    img = np.full((h, w, 3), 235, np.uint8)
    cv2.putText(img, text, (8, int(h * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, h / 45.0,
                (20, 20, 20), max(2, h // 20), cv2.LINE_AA)
    if angle:
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        img = cv2.warpAffine(img, m, (w, h), borderValue=(235, 235, 235))
    return img


@pytest.fixture
def qcfg():
    return dict(DEFAULTS["quality"])


def test_sharp_beats_blurred():
    p = synthetic_plate()
    assert Q.normalized_sharpness(Q._gray(p)) > 3 * Q.normalized_sharpness(
        Q._gray(cv2.GaussianBlur(p, (9, 9), 4)))


def test_sharpness_does_not_depend_much_on_size():
    small = Q.normalized_sharpness(Q._gray(synthetic_plate(240, 60)))
    big = Q.normalized_sharpness(Q._gray(synthetic_plate(480, 120)))
    assert 0.3 < small / big < 3.0


def test_angle_of_level_and_tilted_text():
    assert abs(Q.text_angle(Q._gray(synthetic_plate()))) < 5
    tilted = Q.text_angle(Q._gray(synthetic_plate(angle=25)))
    assert abs(tilted) > 12


def test_gate_rejects_narrow_blurred_tilted(qcfg):
    ok = Q.evaluate(Q.measure(synthetic_plate(240, 60), 0.8), qcfg)
    assert ok.passes and 0 < ok.score <= 1

    narrow = Q.evaluate(Q.measure(synthetic_plate(80, 20), 0.8), qcfg)
    assert not narrow.passes and narrow.reason.startswith("narrow")

    blurred = Q.evaluate(Q.measure(cv2.GaussianBlur(synthetic_plate(240, 60), (21, 21), 9), 0.8), qcfg)
    assert not blurred.passes and blurred.reason.startswith("blurred")

    qcfg["max_angle"] = 10
    tilted = Q.evaluate(Q.measure(synthetic_plate(240, 60, angle=25), 0.8), qcfg)
    assert not tilted.passes and tilted.reason.startswith("tilted")


def test_two_row_plates_have_their_own_width_limit(qcfg):
    two_row = np.full((60, 90, 3), 235, np.uint8)
    q = Q.measure(two_row, 0.8)
    assert q.two_row
    qcfg["min_sharpness"] = 0
    assert Q.evaluate(q, qcfg).passes          # 90 px >= min_width_two_row (60)
    qcfg["min_width_two_row"] = 100
    assert not Q.evaluate(Q.measure(two_row, 0.8), qcfg).passes


def test_bigger_sharper_crop_scores_higher(qcfg):
    a = Q.evaluate(Q.measure(synthetic_plate(120, 30), 0.6), qcfg)
    b = Q.evaluate(Q.measure(synthetic_plate(240, 60), 0.9), qcfg)
    assert b.score > a.score


# ---------------------------------------------------------------- geometry

def test_point_in_polygon():
    sq = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert G.point_in_polygon((5, 5), sq)
    assert not G.point_in_polygon((15, 5), sq)
    assert G.point_in_polygon((5, 5), [])         # no zone = everywhere


def test_side_of_line():
    a, b = (0, 0), (10, 0)                         # walking right
    assert G.side_of_line((5, -5), a, b) == 1      # above = left-hand side
    assert G.side_of_line((5, 5), a, b) == -1


def moving(dy, n=10, h=100.0, x=500.0, y0=300.0):
    m = G.TrackMotion()
    for i in range(n):
        y = y0 + dy * i
        m.add(i * 0.1, (x - 50, y - h, x + 50, y))
    return m


def test_direction_from_line_crossing():
    cam = dict(direction="auto", line=[[0.0, 0.5], [1.0, 0.5]], entry_side="left",
               motion_entry="down")
    down = moving(40, y0=300)                      # crosses y = 500 going down
    assert G.direction(down, cam, 1000, 1000) == "entry"
    up = moving(-40, y0=700)
    assert G.direction(up, cam, 1000, 1000) == "exit"
    short = moving(1, y0=300)                      # never reaches the line
    assert G.direction(short, cam, 1000, 1000) == ""


def test_direction_from_motion_and_fixed():
    cam = dict(direction="auto", line=[], motion_entry="down")
    assert G.direction(moving(30), cam, 1000, 1000) == "entry"
    assert G.direction(moving(-30), cam, 1000, 1000) == "exit"
    assert G.direction(moving(0.5), cam, 1000, 1000) == ""
    assert G.direction(moving(0), dict(cam, direction="exit"), 1000, 1000) == "exit"


def test_stationary_and_travel():
    parked = G.TrackMotion()
    for i in range(80):
        parked.add(i * 0.1, (100, 100, 300, 300 + (i % 2)))
    assert parked.is_stationary(7.9, 5.0, 0.08)
    assert parked.travel() < 0.1

    mover = moving(20, n=60)
    assert not mover.is_stationary(5.9, 5.0, 0.08)
    assert mover.travel() > 1.0
    assert mover.speed_px_s() == pytest.approx(200, rel=0.05)


def test_not_stationary_before_the_time_is_up():
    m = G.TrackMotion()
    for i in range(10):
        m.add(i * 0.1, (100, 100, 300, 300))
    assert not m.is_stationary(0.9, 5.0, 0.08)


def test_speed_kmh():
    assert G.speed_kmh(100, 0.0) is None
    assert G.speed_kmh(100, 0.05) == pytest.approx(18.0)


# ---------------------------------------------------------------- timing

def test_latency_percentiles():
    s = LatencyStats(window=50)
    for ms in range(1, 101):
        s.add("ocr", ms / 1000.0)
    all_ = s.summary()["stages"]["ocr"]
    assert all_["n"] == 100
    assert all_["p50"] == pytest.approx(50.5, abs=0.6)
    assert all_["p95"] == pytest.approx(95.05, abs=0.6)
    assert s.summary(recent=True)["stages"]["ocr"]["n"] == 50
    assert "ocr" in s.table()
