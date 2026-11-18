"""Compare plate logs against ground truth.

    python tools/evaluate.py --truth tests/data/gtm_truth.txt \
        --anpr outputs/test_runs/gtm_anpr --legacy outputs/test_runs/gtm_legacy

Ground truth file: one vehicle per line, "PLATE  mm:ss" (time in the video
when the vehicle is first seen; optional), '#' starts a comment. The same
plate may appear twice (two visits).

Systems compared (A-C all come from ONE anpr.py run made with --debug, so
they see exactly the same detections and OCR readings):
    A  per-frame OCR, no tracking / no voting: every valid OCR reading is
       logged, except an identical text logged in the last 10 s (the
       simplest de-duplication)
    B  tracking, no voting: one record per vehicle track = its single most
       confident reading
    C  tracking + voting: the anpr.py event log (provisional / final rows)
    D  the earlier lpr.py pipeline (its register CSV), if --legacy is given

Metrics (per system):
    right      share of the logged plate records that are exactly right
               (a lower bound: a correct read of a vehicle missing from the
               truth list counts as 'false')
    exact      share of truth vehicles with at least one record EXACTLY right
    CER        character error rate of the best record per truth vehicle
               (Levenshtein / length; a missed vehicle counts 1.0)
    CER found  the same over found vehicles only
    missed     truth vehicles with no record within 3 edits
    dup/veh    extra records per found vehicle (0 = one record each)
    wrong      records matched to a vehicle but with a wrong plate
    false      records not within 3 edits of any truth vehicle
"""

import argparse
import csv
import glob
import json
import os
import sqlite3
import sys


def lev(a, b):
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def parse_time(s):
    if not s:
        return None
    s = s.strip()
    if ":" in s:
        m, sec = s.split(":")
        return int(m) * 60 + float(sec)
    return float(s)


def load_truth(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.split()
            out.append(dict(plate=parts[0].upper(), t=parse_time(parts[1]) if len(parts) > 1 else None))
    return out


def records_anpr(run_dir):
    con = sqlite3.connect(os.path.join(run_dir, "anpr.db"))
    rows = con.execute("SELECT plate, video_time, status FROM events "
                       "WHERE status IN ('provisional', 'final') AND plate != ''").fetchall()
    unread = con.execute("SELECT COUNT(*) FROM events WHERE status = 'unread'").fetchone()[0]
    con.close()
    return [dict(plate=p, t=parse_time(vt)) for p, vt, _s in rows], unread


def load_reads(run_dir):
    reads = []
    path = os.path.join(run_dir, "reads.jsonl")
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("valid") and r.get("passed", True):
                reads.append(r)
    return reads


def records_per_frame(reads, repeat_s=10.0):
    out, last = [], {}
    for r in sorted(reads, key=lambda r: r["pos"]):
        if r["text"] in last and r["pos"] - last[r["text"]] < repeat_s:
            continue
        last[r["text"]] = r["pos"]
        out.append(dict(plate=r["text"], t=r["pos"]))
    return out


def records_best_read(reads):
    best = {}
    for r in reads:
        b = best.get(r["track"])
        if b is None or r["conf"] > b["conf"]:
            best[r["track"]] = r
    return [dict(plate=r["text"], t=r["pos"]) for r in best.values()]


def records_legacy(run_dir):
    out = []
    for path in sorted(glob.glob(os.path.join(run_dir, "register", "*.csv"))):
        with open(path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                out.append(dict(plate=row["plate"], t=parse_time(row.get("video_time"))))
    return out


def score(truth, records, window=30.0, max_edits=3):
    """Assign each record to the closest truth vehicle (time window when
    both have times), then compute the metrics."""
    matched = {i: [] for i in range(len(truth))}
    false = 0
    for rec in records:
        best = None
        for i, tv in enumerate(truth):
            if tv["t"] is not None and rec["t"] is not None and abs(tv["t"] - rec["t"]) > window:
                continue
            d = lev(rec["plate"], tv["plate"])
            dt = abs(tv["t"] - rec["t"]) if tv["t"] is not None and rec["t"] is not None else 0
            key = (d, dt)
            if d <= max_edits and (best is None or key < best[0]):
                best = (key, i)
        if best is None:
            false += 1
        else:
            matched[best[1]].append(rec)

    n = len(truth)
    exact = found = wrong = extra = right_records = 0
    cer_all, cer_found = [], []
    per_vehicle = []
    for i, tv in enumerate(truth):
        recs = matched[i]
        if not recs:
            cer_all.append(1.0)
            per_vehicle.append((tv, "", None, 0))
            continue
        found += 1
        best = min(recs, key=lambda r: lev(r["plate"], tv["plate"]))
        c = lev(best["plate"], tv["plate"]) / float(len(tv["plate"]))
        cer_all.append(c)
        cer_found.append(c)
        exact += any(r["plate"] == tv["plate"] for r in recs)
        right_records += sum(1 for r in recs if r["plate"] == tv["plate"])
        wrong += sum(1 for r in recs if r["plate"] != tv["plate"])
        extra += len(recs) - 1
        per_vehicle.append((tv, best["plate"], c, len(recs)))
    return dict(
        records=len(records), exact=exact / n if n else 0.0, exact_n=exact,
        precision=right_records / len(records) if records else 0.0,
        cer=sum(cer_all) / n if n else 0.0,
        cer_found=sum(cer_found) / len(cer_found) if cer_found else 0.0,
        missed=n - found, dup=extra / found if found else 0.0, extra=extra,
        wrong=wrong, false=false, per_vehicle=per_vehicle,
    )


def fmt_t(t):
    return "" if t is None else f"{int(t) // 60:02d}:{int(t) % 60:02d}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", required=True)
    ap.add_argument("--anpr", help="anpr.py run folder (made with --debug for A and B)")
    ap.add_argument("--legacy", help="tools/run_legacy.py output folder")
    ap.add_argument("--window", type=float, default=30.0)
    ap.add_argument("--from", dest="t_from", default=None,
                    help="only this part of the video, e.g. --from 15:00 --to 30:00")
    ap.add_argument("--to", dest="t_to", default=None)
    ap.add_argument("--json", help="also write the numbers here")
    ap.add_argument("--details", action="store_true", help="per-vehicle table")
    args = ap.parse_args(argv)

    truth = load_truth(args.truth)
    systems = []
    if args.anpr:
        if os.path.isfile(os.path.join(args.anpr, "reads.jsonl")):
            reads = load_reads(args.anpr)
            systems.append(("A per-frame OCR, no tracking/voting", records_per_frame(reads)))
            systems.append(("B tracking, best single read", records_best_read(reads)))
        recs, unread = records_anpr(args.anpr)
        systems.append(("C tracking + voting (anpr.py)", recs))
    if args.legacy:
        systems.append(("D earlier pipeline (lpr.py)", records_legacy(args.legacy)))

    lo = parse_time(args.t_from) if args.t_from else None
    hi = parse_time(args.t_to) if args.t_to else None
    if lo is not None or hi is not None:
        def inside(t):
            return t is None or ((lo is None or t >= lo) and (hi is None or t < hi))
        truth = [t for t in truth if inside(t["t"])]
        systems = [(n, [r for r in recs if inside(r["t"])]) for n, recs in systems]
        print(f"video {args.t_from or '00:00'} - {args.t_to or 'end'}")

    print(f"truth: {len(truth)} vehicles ({args.truth})")
    head = f"{'system':<38}{'records':>8}{'right':>7}{'exact':>8}{'CER':>7}{'CER found':>10}" \
           f"{'missed':>7}{'dup/veh':>8}{'wrong':>6}{'false':>6}"
    print(head)
    results = {}
    for name, recs in systems:
        s = score(truth, recs, args.window)
        results[name] = {k: v for k, v in s.items() if k != "per_vehicle"}
        print(f"{name:<38}{s['records']:>8}{s['precision']:>6.0%} {s['exact']:>7.0%} {s['cer']:>6.3f}{s['cer_found']:>10.3f}"
              f"{s['missed']:>7}{s['dup']:>8.2f}{s['wrong']:>6}{s['false']:>6}")
        if args.details:
            for tv, best, c, n in s["per_vehicle"]:
                flag = "ok" if best == tv["plate"] else ("MISSED" if not best else "WRONG")
                print(f"    {tv['plate']:<11} {fmt_t(tv['t']):>5}  -> {best or '-':<11} x{n}  {flag}")
    if args.anpr:
        print(f"(anpr.py also logged {unread} vehicle(s) as 'unread' - no plate claimed)")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(dict(truth=len(truth), systems=results), f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
