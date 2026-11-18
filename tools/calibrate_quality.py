"""Set the OCR quality gate (config: quality.*) for ONE camera from data.

1. Record a few minutes of the camera (or use a recording) and run it in
   calibration mode - every plate crop is read, also those the gate would
   reject:
       python anpr.py --video clip.mp4 --every-frame --headless --debug \
           --set quality.calibrate=true --set quality.min_sharpness=0 --out outputs/test_runs/calib
2. Write the plates that really passed into a truth file (PLATE mm:ss per
   line, see tests/data/gtm_truth.txt); the crops of every vehicle are in
   <out>/debug_tracks/ to help.
3. python tools/calibrate_quality.py outputs/test_runs/calib truth.txt

It prints, per crop width / sharpness / tilt / OCR confidence band, how many
readings were exactly right and how many were wrong-but-valid-looking
(those are the dangerous ones), and suggests floors that keep 95 % of the
right readings.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as E  # noqa: E402


def label(reads, truth, window=25.0):
    out = []
    for r in reads:
        best = None
        for tv in truth:
            if tv["t"] is not None and abs(tv["t"] - r["pos"]) > window:
                continue
            d = E.lev(r["text"] or r["raw"], tv["plate"])
            if d <= 3 and (best is None or d < best[0]):
                best = (d, tv["plate"])
        if best:
            out.append((r, best[1]))
    return out


def table(rows, name, key, edges):
    print(f"\n{name}")
    print(f"  {'band':>15} {'reads':>6} {'right %':>8} {'wrong-valid %':>14}")
    for lo, hi in zip(edges, edges[1:]):
        sel = [(r, g) for r, g in rows if lo <= key(r) < hi]
        if not sel:
            continue
        right = sum(r["text"] == g for r, g in sel)
        wrong = sum(bool(r["text"]) and r["text"] != g for r, g in sel)
        print(f"  {lo:>7g}-{hi:<7g} {len(sel):>6} {100 * right / len(sel):>8.0f} "
              f"{100 * wrong / len(sel):>14.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("truth")
    args = ap.parse_args()

    reads = [json.loads(line) for line in open(os.path.join(args.run, "reads.jsonl"), encoding="utf-8")]
    rows = label(reads, E.load_truth(args.truth))
    if not rows:
        sys.exit("No readings match the truth file.")
    print(f"{len(rows)} readings on vehicles in the truth file")

    for two_row in (False, True):
        sub = [(r, g) for r, g in rows if r["two_row"] == two_row]
        if not sub:
            continue
        print(f"\n===== {'two-row' if two_row else 'single-row'} plates ({len(sub)} readings)")
        table(sub, "plate width (px)", lambda r: r["w"], [0, 40, 60, 80, 100, 120, 150, 200, 400, 4000])
        sharp = np.array([r["sharp"] for r, _g in sub])
        edges = sorted(set(np.round(np.percentile(sharp, [0, 10, 25, 50, 75, 90, 100]), 3)))
        table(sub, "sharpness (quality.min_sharpness)", lambda r: r["sharp"], edges + [edges[-1] + 1])
        table(sub, "tilt |degrees| (quality.max_angle)", lambda r: abs(r["angle"]), [0, 5, 10, 15, 20, 30, 90])
        table(sub, "OCR confidence (vote.min_mean_conf)", lambda r: r["conf"], [0, 50, 70, 80, 90, 95, 101])

        right = [r for r, g in sub if r["text"] == g]
        if right:
            print("\n  suggested floors (keep 95 % of the right readings):")
            print(f"    width     >= {np.percentile([r['w'] for r in right], 5):.0f} px")
            print(f"    sharpness >= {np.percentile([r['sharp'] for r in right], 5):.3f}")
            print(f"    tilt      <= {np.percentile([abs(r['angle']) for r in right], 95):.0f} deg")


if __name__ == "__main__":
    main()
