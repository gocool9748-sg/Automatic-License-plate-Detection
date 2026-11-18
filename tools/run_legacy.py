"""Run the earlier pipeline (src/lpr.py, plate tracking + plate clusters)
headless on a video, for before/after comparisons with anpr.py.

    python tools/run_legacy.py videos/gtm.mp4 --out outputs/test_runs/gtm_legacy

It plays the video at real speed (like videotest.py, ACCURACY_MODE off) and
writes the usual register CSV to <out>/register/.
"""

import argparse
import os
import sys
import threading

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

import lpr  # noqa: E402
import videotest  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", required=True)
    ap.add_argument("--duration", type=float, default=0.0, help="stop after this many seconds")
    args = ap.parse_args()

    out = os.path.abspath(args.out)
    settings = dict(videotest.SETTINGS)
    settings.update(
        VIDEO_PATH=os.path.abspath(args.video),
        HEADLESS=True,
        SEPARATE_TEST_OUTPUTS=False,
        OUTPUT_DIR=out,
        RESULTS_LOG=os.path.join(out, "results.log"),
        EVIDENCE_DIR=os.path.join(out, "evidence"),
        REGISTER_DIR=os.path.join(out, "register"),
        HARD_CASES_DIR=os.path.join(out, "dataset"),
        DEBUG_CROPS_DIR=os.path.join(out, "debug_crops"),
        DEBUG_SAVE_CROPS=False,
        SAVE_HARD_CASES=False,
        PROFILE=False,
    )
    lpr.configure(**settings)
    os.makedirs(out, exist_ok=True)
    if args.duration:
        threading.Timer(args.duration, lpr._request_shutdown).start()
    lpr.main()


if __name__ == "__main__":
    main()
