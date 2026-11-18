"""Main-gate features in lpr.py: plate types from colours, the banner filter
keeping coloured plates, the OCR reader's whole-plate / two-row logic, the
register layout, test-run output folders, model file choice and the Jetson
camera pipeline. torch and ultralytics are stubbed out."""

import csv
import sys
import types
from pathlib import Path

import cv2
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

WHITE, BLACK = (255, 255, 255), (20, 20, 20)
YELLOW, GREEN, RED, NAVY = (0, 215, 255), (40, 140, 20), (30, 30, 200), (60, 25, 15)
SCENE = np.dstack([np.full((60, 60), v, np.uint8) for v in (30, 120, 200)])  # colourful


def plate(bg, fg, w=240, h=60, text="TN09AB1234"):
    img = np.full((h, w, 3), bg, np.uint8)
    cv2.putText(img, text, (10, int(h * 0.7)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, fg, 3)
    return img


@pytest.mark.parametrize("bg, fg, expected", [
    (WHITE, BLACK, "PRIVATE"),
    (YELLOW, BLACK, "COMMERCIAL"),
    (GREEN, WHITE, "EV"),
    (GREEN, YELLOW, "EV-COMMERCIAL"),
    (BLACK, YELLOW, "RENTAL"),
    (RED, WHITE, "TEMPORARY"),
])
def test_plate_type_from_colours(bg, fg, expected):
    assert lpr.plate_type("TN09AB1234", plate(bg, fg), SCENE) == expected


def test_bh_series_is_bharat_whatever_the_colour():
    assert lpr.plate_type("22BH1234AA", plate(WHITE, BLACK), SCENE) == "BHARAT"


def test_no_plate_type_at_night_in_black_and_white():
    gray = cv2.cvtColor(cv2.cvtColor(plate(YELLOW, BLACK), cv2.COLOR_BGR2GRAY),
                        cv2.COLOR_GRAY2BGR)
    assert lpr.plate_type("TN09AB1234", gray, gray) == ""


@pytest.mark.parametrize("bg, fg, banner", [
    (NAVY, WHITE, True),       # "COLLEGE BUS" windshield banner
    (BLACK, WHITE, True),
    (GREEN, WHITE, False),     # EV plate
    (RED, WHITE, False),       # temporary plate
    (BLACK, YELLOW, False),    # rental plate
    (WHITE, BLACK, False),     # normal plate
])
def test_dark_banner_filter_keeps_real_coloured_plates(bg, fg, banner):
    assert lpr.plate_is_dark_banner(plate(bg, fg)) is banner


# ---------------- OCR reader logic (fake backend) ----------------

class FakeReader(lpr.PlateReader):
    batched = True

    def __init__(self, answers):
        self.answers = answers      # callable: image -> (text, conf)
        self.calls = []

    def read_raw(self, images):
        self.calls.append(len(images))
        return [self.answers(im) for im in images]


def two_row_plate():
    img = np.full((90, 150, 3), 255, np.uint8)
    cv2.putText(img, "TN 45", (12, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.9, BLACK, 3)
    cv2.putText(img, "AX 5428", (12, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, BLACK, 3)
    return img


def test_confident_whole_plate_skips_the_row_split():
    reader = FakeReader(lambda im: ("TN45AX5428", 95.0))
    assert reader.recognize(two_row_plate()) == ("TN45AX5428", 95.0)
    assert reader.calls == [2]          # whole plate only, one batch


def test_two_row_plate_falls_back_to_its_rows_side_by_side():
    def answers(im):
        h, w = im.shape[:2]
        if w / h < 2.4:                 # the whole (square) plate: unreadable
            return ("TN45", 40.0)
        return ("TN45AX5428", 93.0)     # the rows joined into one line

    reader = FakeReader(answers)
    assert reader.recognize(two_row_plate()) == ("TN45AX5428", 93.0)
    assert reader.calls == [2, 2]       # whole plate, then the joined rows


def test_valid_whole_plate_reading_is_kept_for_a_two_row_plate():
    reader = FakeReader(lambda im: ("TN45AX5428", 60.0) if im.shape[1] / im.shape[0] < 2.4
                        else ("TN45AX5429", 99.0))
    assert reader.recognize(two_row_plate())[0] == "TN45AX5428"
    assert reader.calls == [2]


def test_join_rows_puts_the_rows_on_one_line():
    from ocr_engine import join_rows
    top = np.full((20, 60, 3), 255, np.uint8)
    bottom = np.full((24, 70, 3), 255, np.uint8)
    line = join_rows([top, bottom])
    assert line.shape[0] == 24
    assert line.shape[1] > 60 + 70          # both rows + a gap
    assert line.shape[1] / line.shape[0] > 4


def test_banner_text_is_rejected_and_flagged():
    reader = FakeReader(lambda im: ("COLLEGE BUS", 99.0))
    assert reader.recognize(plate(NAVY, WHITE)) == ("", 0.0)
    assert reader.last_junk is True


def test_tiny_or_blurred_crops_are_not_read():
    reader = FakeReader(lambda im: ("TN45AX5428", 95.0))
    assert reader.recognize(np.zeros((10, 10, 3), np.uint8)) == ("", 0.0)
    assert reader.recognize(np.full((40, 200, 3), 128, np.uint8)) == ("", 0.0)
    assert reader.calls == []


# ---------------- register, outputs, models, camera ----------------

RECORD = {
    "plate": "TN45AX5428", "plate_type": "PRIVATE", "vehicle_type": "SUV",
    "ocr_confidence": 97.0, "first_seen": "2026-11-12 08:15:02",
    "video_time": "01:05",
}


def test_register_has_the_new_columns(monkeypatch, tmp_path):
    monkeypatch.setattr(lpr, "REGISTER_DIR", str(tmp_path))
    monkeypatch.setattr(lpr, "known_plates", set())
    monkeypatch.setattr(lpr, "known_plate_labels", {})
    lpr.write_register(RECORD, "p.jpg", "v.jpg")

    with open(tmp_path / "2026-11-12.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["plate_type"] == "PRIVATE"
    assert rows[0]["vehicle"] == "SUV"
    assert rows[0]["video_time"] == "01:05"


def test_old_register_layout_is_never_mixed(monkeypatch, tmp_path):
    old = tmp_path / "2026-11-12.csv"
    old.write_text("date,time,plate,bus,vehicle,confidence,in_fleet,plate_image,"
                   "vehicle_image\n2026-11-12,08:00:00,TN01A1111,,CAR,90,,,\n")
    monkeypatch.setattr(lpr, "REGISTER_DIR", str(tmp_path))
    monkeypatch.setattr(lpr, "known_plates", set())
    lpr.write_register(RECORD, "", "")

    assert old.read_text().count("\n") == 2                     # untouched
    assert (tmp_path / "2026-11-12_2.csv").read_text().startswith(
        ",".join(lpr.REGISTER_COLUMNS))


@pytest.mark.parametrize("fps, frame, expected", [
    (None, 300, ""), (25.0, None, ""), (25.0, 1625, "01:05"), (30.0, 0, "00:00"),
])
def test_video_time(monkeypatch, fps, frame, expected):
    monkeypatch.setattr(lpr, "video_fps_for_log", fps)
    assert lpr.format_video_time(frame) == expected


def test_video_runs_write_to_their_own_folder(monkeypatch):
    for name in ("OUTPUT_DIR", "RESULTS_LOG", "EVIDENCE_DIR", "REGISTER_DIR",
                 "HARD_CASES_DIR", "DEBUG_CROPS_DIR"):
        monkeypatch.setattr(lpr, name, getattr(lpr, name))

    run_dir = lpr.use_test_run_outputs("/videos/cb3.mp4")
    assert Path(run_dir).parent.name == "test_runs"
    assert Path(run_dir).name.startswith("cb3_")
    for d in (lpr.REGISTER_DIR, lpr.EVIDENCE_DIR, lpr.RESULTS_LOG, lpr.HARD_CASES_DIR):
        assert d.startswith(run_dir)


def test_tensorrt_engine_is_preferred_when_present(monkeypatch, tmp_path):
    pt = tmp_path / "best.pt"
    pt.write_bytes(b"")
    monkeypatch.setattr(lpr, "PREFER_EXPORTED_MODELS", True)
    assert lpr.resolve_model_path(str(pt)) == str(pt)

    (tmp_path / "best.engine").write_bytes(b"")
    assert lpr.resolve_model_path(str(pt)) == str(tmp_path / "best.engine")

    monkeypatch.setattr(lpr, "PREFER_EXPORTED_MODELS", False)
    assert lpr.resolve_model_path(str(pt)) == str(pt)


def test_gstreamer_pipeline(monkeypatch):
    monkeypatch.setattr(lpr, "USE_GSTREAMER", True)
    monkeypatch.setattr(lpr, "CAMERA_CODEC", "h265")
    pipe = lpr.gstreamer_pipeline("rtsp://cam/stream1")
    assert "nvv4l2decoder" in pipe and "rtph265depay" in pipe and "appsink" in pipe

    assert lpr.gstreamer_pipeline(0) == ""                  # USB webcam
    monkeypatch.setattr(lpr, "USE_GSTREAMER", False)
    assert lpr.gstreamer_pipeline("rtsp://cam/stream1") == ""


def test_roi_id_is_not_reused_by_a_plate_of_a_very_different_size(monkeypatch):
    # gate_sample.mp4: a far-away 26 px plate, then a car's 62 px plate
    # arrives at the same spot - it must get its own id.
    monkeypatch.setattr(lpr, "roi_tracks", {})
    monkeypatch.setattr(lpr, "frame_count", 100)
    far = lpr._assign_roi_id((1061, 275, 1087, 285))
    lpr.frame_count = 105
    assert lpr._assign_roi_id((1062, 275, 1088, 286)) == far      # same plate
    lpr.frame_count = 110
    assert lpr._assign_roi_id((1040, 260, 1102, 300)) != far      # 62 px: new


def test_tracker_id_back_after_a_gap_is_a_new_plate(monkeypatch):
    # cb3.mp4 at real-time speed: the next bus in the same lane got the old
    # tracker id of the bus before it.
    monkeypatch.setattr(lpr, "track_last_box", {})
    monkeypatch.setattr(lpr, "track_alias", {})
    monkeypatch.setattr(lpr, "frame_count", 10)
    box = (900, 800, 1000, 830)
    assert lpr.stable_track_id(7, box) == 7
    lpr.frame_count = 11
    assert lpr.stable_track_id(7, box) == 7                 # same plate, next frame

    b, f, t = lpr.track_last_box[7]
    lpr.track_last_box[7] = (b, f, t - lpr.TRACK_MAX_GAP_SECONDS - 1)
    lpr.frame_count = 12
    new_id = lpr.stable_track_id(7, box)                     # next bus, same spot
    assert new_id != 7
    lpr.frame_count = 13
    assert lpr.stable_track_id(7, box) == new_id             # and it stays


def test_bicycles_get_no_plate_search_but_bikes_do():
    assert "BICYCLE" in lpr.NO_PLATE_TYPES
    assert "BIKE" not in lpr.NO_PLATE_TYPES
    assert {"BIKE", "AUTO"} <= lpr.SMALL_PLATE_TYPES
