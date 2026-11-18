"""Unit tests for the vehicle box helpers in lpr.py.

torch and ultralytics are stubbed out so these run without a GPU or the
heavy ML dependencies (see tests/test_plate_text.py).
"""

import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

for name in ("torch", "ultralytics"):
    if name not in sys.modules:
        stub = types.ModuleType(name)
        if name == "ultralytics":
            stub.YOLO = object
        sys.modules[name] = stub

import lpr  # noqa: E402


@pytest.mark.parametrize("original, expected", [
    ("Sedan", "CAR"),
    ("Truck", "TRUCK"),
    ("Mini-bus", "MINIBUS"),
    ("Bus", "BUS"),
    ("SUV", "SUV"),
    ("LCV", "LCV"),
    ("Bicycle", "BICYCLE"),
    ("Three-wheeler", "AUTO"),
    ("Two-wheeler", "BIKE"),
    ("Spaceship", "OTHER"),   # unknown classes fall back to OTHER
])
def test_map_vehicle_class(original, expected):
    assert lpr.map_vehicle_class(original) == expected


def test_iou_of_identical_boxes_is_one():
    box = (10, 10, 50, 50)
    assert lpr.box_iou(box, box) == pytest.approx(1.0)


def test_iou_of_disjoint_boxes_is_zero():
    assert lpr.box_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_iou_of_half_overlap():
    # Two 10x10 boxes overlapping in a 5x10 strip: 50 / (100 + 100 - 50).
    iou = lpr.box_iou((0, 0, 10, 10), (5, 0, 15, 10))
    assert iou == pytest.approx(50 / 150)


def test_iou_of_degenerate_boxes_is_zero():
    assert lpr.box_iou((5, 5, 5, 5), (5, 5, 5, 5)) == 0.0


def test_containment_of_box_inside_another_is_one():
    outer = (0, 0, 100, 100)
    inner = (10, 10, 30, 30)
    _iou, contain = lpr._overlap(outer, inner)
    assert contain == pytest.approx(1.0)
    _iou, contain = lpr._overlap(inner, outer)
    assert contain == pytest.approx(1.0)


@pytest.mark.parametrize("point, inside", [
    ((5, 5), True),
    ((0, 0), True),      # edges count as inside
    ((10, 10), True),
    ((11, 5), False),
    ((5, -1), False),
])
def test_point_inside_box(point, inside):
    assert lpr.point_inside_box(*point, (0, 0, 10, 10)) is inside


def test_suppress_keeps_highest_confidence_duplicate():
    weak = (0, 0, 100, 100, "CAR", 0.50)
    strong = (2, 2, 102, 102, "CAR", 0.90)
    assert lpr.suppress_duplicate_vehicle_detections([weak, strong]) == [strong]


def test_suppress_treats_contained_box_as_duplicate_across_classes():
    big = (0, 0, 200, 200, "BUS", 0.80)
    inside = (20, 20, 80, 80, "CAR", 0.60)
    assert lpr.suppress_duplicate_vehicle_detections([inside, big]) == [big]


def test_suppress_keeps_separate_vehicles_strongest_first():
    right = (300, 0, 400, 100, "CAR", 0.95)
    left = (0, 0, 100, 100, "BIKE", 0.40)
    assert lpr.suppress_duplicate_vehicle_detections([left, right]) == [right, left]


def test_suppress_passes_through_zero_or_one_detection():
    assert lpr.suppress_duplicate_vehicle_detections([]) == []
    one = [(0, 0, 10, 10, "CAR", 0.5)]
    assert lpr.suppress_duplicate_vehicle_detections(one) == one
