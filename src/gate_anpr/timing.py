"""Per-stage latency, reported as p50 / p95 / max in milliseconds.

Frame stages (one sample per processed frame):
    decode    reading + decoding the frame in the stream thread
    capture   time the decoded frame waited before the pipeline took it
    vehicle   vehicle detection + ByteTrack
    plate     plate detection inside the vehicle boxes (+ crop scoring)
    ocr       plate OCR (one batched call)
    vote      voting, track bookkeeping, event decisions
    process   vehicle + plate + ocr + vote (pipeline time for the frame)
    e2e       end to end: decode + capture + process
              (frame decoded -> result ready; the camera's own encode and the
              network add to this, but are not visible to this computer)

Event stages (one sample per vehicle event):
    log                 event queued -> written to SQLite + proof images saved
    read_to_log         first plate reading of the vehicle -> provisional log
    confident_to_log    first confident reading (>= ocr.confident_read_conf) -> log
"""

import collections
import json
import threading

import numpy as np

FRAME_STAGES = ("decode", "capture", "vehicle", "plate", "ocr", "vote", "process", "e2e")
EVENT_STAGES = ("log", "read_to_log", "confident_to_log")


class LatencyStats:
    """Thread-safe. Keeps a rolling window (for the periodic table) and every
    sample of the run (for the final report)."""

    def __init__(self, window=3000, keep_all=200000):
        self.lock = threading.Lock()
        self.window = window
        self.keep_all = keep_all
        self.recent = collections.defaultdict(lambda: collections.deque(maxlen=window))
        self.all = collections.defaultdict(list)
        self.counters = collections.Counter()

    def add(self, stage, seconds):
        if seconds is None:
            return
        ms = float(seconds) * 1000.0
        with self.lock:
            self.recent[stage].append(ms)
            samples = self.all[stage]
            if len(samples) < self.keep_all:
                samples.append(ms)

    def count(self, name, n=1):
        with self.lock:
            self.counters[name] += n

    @staticmethod
    def _summary(values):
        if not values:
            return None
        a = np.asarray(values, dtype=np.float64)
        return {
            "n": int(a.size),
            "p50": float(np.percentile(a, 50)),
            "p95": float(np.percentile(a, 95)),
            "max": float(a.max()),
            "mean": float(a.mean()),
        }

    def summary(self, recent=False):
        with self.lock:
            src = self.recent if recent else self.all
            data = {k: list(v) for k, v in src.items()}
            counters = dict(self.counters)
        stages = [s for s in FRAME_STAGES + EVENT_STAGES if s in data]
        stages += sorted(s for s in data if s not in stages)
        return {
            "stages": {s: self._summary(data[s]) for s in stages if data[s]},
            "counters": counters,
        }

    def table(self, recent=False, title=""):
        s = self.summary(recent)
        lines = []
        if title:
            lines.append(title)
        lines.append(f"{'stage':<18}{'n':>7}{'p50 ms':>10}{'p95 ms':>10}{'max ms':>10}")
        for name, v in s["stages"].items():
            lines.append(
                f"{name:<18}{v['n']:>7}{v['p50']:>10.1f}{v['p95']:>10.1f}{v['max']:>10.1f}"
            )
        if s["counters"]:
            lines.append("  " + ", ".join(f"{k} {v}" for k, v in sorted(s["counters"].items())))
        return "\n".join(lines)

    def save_json(self, path, extra=None):
        data = self.summary(recent=False)
        if extra:
            data.update(extra)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
