"""Plate-crop quality: decides which crops are worth an OCR call.

Measured per crop:
    width, height   plate box size in pixels (full-resolution frame)
    sharpness       variance of the Laplacian, measured after scaling the crop
                    to a fixed 48 px height AND unit contrast, so a small and a
                    big sharp plate, or a faint and a high-contrast one, score
                    alike while blur scores low
    angle           tilt of the text in degrees (orientation of the text
                    pixels' second moments; 0 = level)
    two_row         plate shape suggests two text rows (width/height small)

The gate (passes) uses hard thresholds; the score (0-1) ranks crops of one
vehicle and weights its votes.
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np

from ocr_engine import text_mask

NORM_HEIGHT = 48


@dataclass
class CropQuality:
    width: int
    height: int
    sharpness: float
    angle: float
    two_row: bool
    det_conf: float = 0.0
    sharpness_raw: float = 0.0
    score: float = 0.0
    passes: bool = False
    reason: str = ""


def _gray(img):
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def raw_sharpness(gray):
    """Laplacian variance at 48 px height (depends on contrast as well as blur)."""
    h, w = gray.shape[:2]
    if h < 4 or w < 4:
        return 0.0
    scale = NORM_HEIGHT / float(h)
    g = cv2.resize(gray, (max(8, int(round(w * scale))), NORM_HEIGHT),
                   interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def normalized_sharpness(gray):
    """Blur measure that does not depend on contrast: the crop is scaled to
    48 px height AND to unit contrast (std 1) before the Laplacian variance.
    (Raw Laplacian variance called faint yellow-on-yellow bus plates
    'blurred' although they read perfectly - cb7.mp4.) The scale still
    differs between cameras (exact readings: ~0.06-0.1 on cb7.mp4, ~1-2 on
    gtm.mp4), so thresholds are set per camera."""
    h, w = gray.shape[:2]
    if h < 4 or w < 4:
        return 0.0
    scale = NORM_HEIGHT / float(h)
    g = cv2.resize(gray, (max(8, int(round(w * scale))), NORM_HEIGHT),
                   interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    g = g.astype(np.float64)
    std = g.std()
    if std < 2.0:            # flat crop: nothing to read
        return 0.0
    return float(cv2.Laplacian((g - g.mean()) / std, cv2.CV_64F).var())


def text_angle(gray):
    """Tilt of the text in degrees (-90..90), from the second moments of the
    text pixels inside the plate (border trimmed)."""
    h, w = gray.shape[:2]
    if h < 8 or w < 16:
        return 0.0
    inner = gray[int(0.12 * h): max(int(0.12 * h) + 2, int(0.88 * h)),
                 int(0.04 * w): max(int(0.04 * w) + 2, int(0.96 * w))]
    mask = text_mask(inner).astype(np.uint8)
    m = cv2.moments(mask, binaryImage=True)
    if m["m00"] < 10:
        return 0.0
    mu20, mu02, mu11 = m["mu20"], m["mu02"], m["mu11"]
    if abs(mu20 - mu02) < 1e-6 and abs(mu11) < 1e-6:
        return 0.0
    return math.degrees(0.5 * math.atan2(2.0 * mu11, mu20 - mu02))


def measure(crop, det_conf=0.0, two_row_max_aspect=2.4):
    h, w = crop.shape[:2]
    gray = _gray(crop)
    return CropQuality(
        width=int(w), height=int(h),
        sharpness=normalized_sharpness(gray),
        angle=text_angle(gray),
        two_row=(w / float(max(h, 1))) < two_row_max_aspect,
        det_conf=float(det_conf),
        sharpness_raw=raw_sharpness(gray),
    )


def _clip01(x):
    return 0.0 if x < 0 else 1.0 if x > 1 else x


def evaluate(q, qcfg):
    """Fill q.score and q.passes / q.reason from the quality settings."""
    min_w = qcfg["min_width_two_row"] if q.two_row else qcfg["min_width"]
    good_w = max(qcfg["good_width"] * (0.6 if q.two_row else 1.0), min_w + 1)

    s_width = _clip01((q.width - 0.5 * min_w) / (good_w - 0.5 * min_w))
    s_sharp = _clip01(q.sharpness / float(qcfg["good_sharpness"]))
    s_angle = _clip01(1.0 - abs(q.angle) / max(float(qcfg["max_angle"]) * 2.0, 1e-6))
    q.score = 0.45 * s_width + 0.30 * s_sharp + 0.10 * s_angle + 0.15 * _clip01(q.det_conf)

    if q.width < min_w:
        q.passes, q.reason = False, f"narrow {q.width}px<{min_w}"
    elif q.height < qcfg["min_height"]:
        q.passes, q.reason = False, f"short {q.height}px"
    elif q.sharpness < qcfg["min_sharpness"]:
        q.passes, q.reason = False, f"blurred {q.sharpness:.0f}"
    elif abs(q.angle) > qcfg["max_angle"]:
        q.passes, q.reason = False, f"tilted {q.angle:.0f}deg"
    else:
        q.passes, q.reason = True, ""
    return q
