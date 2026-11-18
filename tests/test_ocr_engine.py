"""src/ocr_engine.py: CTC decoding, preprocessing and the two-row plate split.
No model or GPU needed."""

import numpy as np
import pytest
import cv2

import ocr_engine
from ocr_engine import ctc_decode, find_row_split, preprocess_row, split_rows

CHARSET = ["<blank>"] + list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ") + [" "]


def probs_for(sequence, length=12):
    """One-hot CTC output for a list of class indices (padded with blanks)."""
    p = np.full((1, length, len(CHARSET)), 0.0, np.float32)
    seq = list(sequence) + [0] * (length - len(sequence))
    for t, idx in enumerate(seq):
        p[0, t, idx] = 0.9
        p[0, t, (idx + 1) % len(CHARSET)] = 0.1
    return p


def idx(ch):
    return CHARSET.index(ch)


def test_ctc_merges_repeats_and_drops_blanks():
    seq = [idx("T"), idx("T"), 0, idx("N"), idx("4"), 0, idx("4"), idx("8")]
    (text, conf), = ctc_decode(probs_for(seq), CHARSET)
    assert text == "TN448"
    assert conf == pytest.approx(90.0)


def test_ctc_all_blank_is_empty_with_zero_confidence():
    (text, conf), = ctc_decode(probs_for([]), CHARSET)
    assert (text, conf) == ("", 0.0)


def test_preprocess_keeps_aspect_and_pads_right():
    img = np.full((24, 80, 3), 255, np.uint8)    # -> 48 x 160, padded to 320
    x = preprocess_row(img)
    assert x.shape == (3, 48, 320)
    assert x.dtype == np.float32
    assert x[:, :, :150].min() == pytest.approx(1.0)     # white -> +1
    assert x[:, :, 170:].max() == pytest.approx(-1.0)    # padding -> -1


def test_preprocess_accepts_grayscale_and_tiny_crops():
    assert preprocess_row(np.zeros((40, 2), np.uint8)).shape == (3, 48, 320)


def plate(lines, w, h, bg=(255, 255, 255), fg=(0, 0, 0)):
    img = np.full((h, w, 3), bg, np.uint8)
    n = len(lines)
    for i, t in enumerate(lines):
        y = int(h * (i + 0.5) / n + 0.18 * h / n)
        cv2.putText(img, t, (int(0.08 * w), y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9 if n == 2 else 1.0, fg, 3, cv2.LINE_AA)
    return img


def test_two_row_plate_is_cut_between_the_rows():
    img = plate(["TN 45", "AX 5428"], 150, 90)
    split = find_row_split(img)
    assert split is not None and 35 <= split <= 55
    top, bottom = split_rows(img)
    assert top.shape[0] + bottom.shape[0] == img.shape[0]    # no overlap


def test_two_row_plate_with_light_text_on_dark_background():
    img = plate(["KA 01", "EV 2020"], 150, 90, bg=(40, 140, 20), fg=(255, 255, 255))
    assert find_row_split(img) is not None


def test_wide_single_row_plate_is_not_split():
    assert split_rows(plate(["TN09AB1234"], 260, 60)) is None


def test_square_crop_without_two_text_rows_is_not_split():
    img = plate(["TN09"], 120, 80)
    assert split_rows(img) is None


def test_blank_crop_is_not_split():
    assert split_rows(np.full((80, 140, 3), 200, np.uint8)) is None


def test_auto_device_does_not_try_tensorrt_off_a_jetson(monkeypatch):
    ort = pytest.importorskip("onnxruntime")
    monkeypatch.setattr(ort, "get_available_providers", lambda: [
        "TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr(ocr_engine.os.path, "isfile", lambda p: False)

    chains = ocr_engine.provider_chains("auto")
    names = [[ocr_engine._provider_name(p) for p in c] for c in chains]
    assert names == [["CUDAExecutionProvider", "CPUExecutionProvider"],
                     ["CPUExecutionProvider"]]

    trt = ocr_engine.provider_chains("trt")
    assert ocr_engine._provider_name(trt[0][0]) == "TensorrtExecutionProvider"
