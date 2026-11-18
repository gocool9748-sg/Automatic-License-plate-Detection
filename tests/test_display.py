"""Display-only behaviour: the clean view (SHOW_DEBUG = False) hides guesses,
and FP16 arguments are only passed to YOLO when FP16 is on.
torch and ultralytics are stubbed out."""

import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

for name in ("torch", "ultralytics"):
    if name not in sys.modules:
        stub = types.ModuleType(name)
        if name == "ultralytics":
            stub.YOLO = object
        sys.modules[name] = stub

import lpr  # noqa: E402


@pytest.fixture
def clean_state(monkeypatch):
    for attr, value in (
        ("stable_text", {}),
        ("latest_ocr", {}),
        ("track_to_cluster", {}),
    ):
        monkeypatch.setattr(lpr, attr, value)
    return monkeypatch


def drawn(frame):
    return int(frame.any())


def test_clean_view_hides_boxes_without_a_reading(clean_state):
    clean_state.setattr(lpr, "SHOW_DEBUG", False)
    frame = np.zeros((200, 300, 3), np.uint8)
    lpr.draw_result(frame, 50, 100, 150, 130, 7, "BUS", 0.9)
    assert drawn(frame) == 0


def test_debug_view_shows_boxes_without_a_reading(clean_state):
    clean_state.setattr(lpr, "SHOW_DEBUG", True)
    frame = np.zeros((200, 300, 3), np.uint8)
    lpr.draw_result(frame, 50, 100, 150, 130, 7, "BUS", 0.9)
    assert drawn(frame) == 1


def test_clean_view_still_shows_a_read_plate(clean_state):
    clean_state.setattr(lpr, "SHOW_DEBUG", False)
    lpr.stable_text[7] = "TN48BK2144"
    frame = np.zeros((200, 300, 3), np.uint8)
    lpr.draw_result(frame, 50, 100, 150, 130, 7, "BUS", 0.9)
    assert drawn(frame) == 1


def test_no_precision_argument_when_fp16_is_off(monkeypatch):
    monkeypatch.setattr(lpr, "HALF", False)
    assert lpr.yolo_precision() == {}


def test_fp16_argument_when_fp16_is_on(monkeypatch):
    monkeypatch.setattr(lpr, "HALF", True)
    monkeypatch.setattr(lpr, "_PRECISION_CACHE", {})
    kw = lpr.yolo_precision()
    assert kw in ({"quantize": 16}, {"half": True})
