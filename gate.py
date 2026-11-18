"""LPR launcher: MAIN GATE (Jetson Orin Nano or gate PC).

Every vehicle that passes (car, SUV, van, bike, auto, bus, minibus, LCV,
truck...) is classified and its plate read, and logged once in the day's
register with proof images (outputs/register/, outputs/evidence/).

    python3 gate.py

Camera and window are set with environment variables, so the service file
(deploy/lpr-gate.service) never needs code changes:

    LPR_CAMERA     0 / 1 (USB webcam) or "rtsp://user:pass@192.168.1.20:554/stream1"
    LPR_CODEC      h264 (default) or h265 - what the IP camera sends
    LPR_HEADLESS   1 = no window (default when there is no screen)

All logic lives in src/lpr.py; this file only picks options.
"""

import os
import sys

# The pipeline code lives in src/.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import lpr  # noqa: E402


def _camera():
    value = os.environ.get("LPR_CAMERA", "0").strip()
    return int(value) if value.isdigit() else value


def _headless():
    value = os.environ.get("LPR_HEADLESS", "").strip().lower()
    if value:
        return value in ("1", "true", "yes")
    # No screen attached (service / SSH session on Linux): run headless.
    return sys.platform.startswith("linux") and not os.environ.get("DISPLAY")


SETTINGS = dict(
    CAMERA_INDEX=_camera(),
    CAMERA_CODEC=os.environ.get("LPR_CODEC", "h264"),
    CAMERA_WIDTH=1920,
    CAMERA_HEIGHT=1080,
    HEADLESS=_headless(),

    # Live gate: always analyse the newest frame (never fall behind).
    ACCURACY_MODE=False,

    # Every vehicle type, every plate type.
    READ_TWO_ROW_PLATES=True,
    # Yellow lorries / school vans also use the main gate: don't turn every
    # yellow "TRUCK" into a BUS (that was a fix for the college-bus camera).
    YELLOW_BODY_IS_BUS=False,

    # Orin Nano budget: the vehicle model every 2nd frame, the plate search
    # on at most 2 vehicles per frame. Raise these on a faster device.
    VEHICLE_INFER_EVERY_N_FRAMES=2,
    ROI_MAX_VEHICLES=2,
    USE_HALF_PRECISION=True,
    MAX_DET_PLATES=20,
    MAX_DET_VEHICLES=40,

    PROFILE=True,                # print where the time goes (tune on the device)
    SHOW_DEBUG=False,
    DEBUG_SAVE_CROPS=False,      # the evidence images are the record
    SAVE_HARD_CASES=True,        # collect retraining data automatically
)


if __name__ == "__main__":
    lpr.configure(**SETTINGS)
    lpr.main()
