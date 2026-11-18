"""Settings for the ANPR service.

Everything lives in one YAML file (config/anpr.yaml). Values missing from
the file come from DEFAULTS below, so the file only needs what differs.
A camera entry may override any top-level section for that camera only:

    cameras:
      - name: gate_in
        source: rtsp://...
        overrides:
          quality: {min_width: 90}

Unknown keys are an error (a typo must not be silently ignored).
Relative paths are resolved against the project folder.
"""

import copy
import logging
import os

import yaml

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT_DIR = os.path.dirname(SRC_DIR)
DEFAULT_CONFIG = os.path.join(ROOT_DIR, "config", "anpr.yaml")

log = logging.getLogger("anpr.config")

DEFAULTS = {
    # "auto" = first CUDA GPU if there is one, else CPU (with a warning).
    # Or "cuda", "cuda:1", "cpu".
    "device": "auto",
    "half": True,                       # FP16 on the GPU (ignored on CPU)

    "models": {
        "vehicle": "models/uvh26_vehicle.pt",
        "plate": "models/best.pt",
        "ocr": "models/plate_ocr.onnx",
        # Use models/<name>.engine (TensorRT, built by tools/export_tensorrt.py
        # on THIS machine) instead of the .pt when it exists.
        "prefer_tensorrt": True,
        "ocr_device": "auto",           # auto / trt / cuda / cpu
    },

    "vehicle": {
        "imgsz": 640,
        "conf": 0.25,
        "iou": 0.5,
        "tracker": "config/bytetrack_vehicle.yaml",
        "min_box_height": 60,           # px; smaller (far away) vehicles are ignored
        "no_plate_types": ["BICYCLE"],
        "max_det": 50,
    },

    "plate": {
        "imgsz": 640,
        "conf": 0.25,
        "grayscale": True,              # the plate model finds yellow-on-yellow plates in gray
        "max_vehicles_per_frame": 6,    # plate search on at most this many vehicles per frame
        "max_plates_per_vehicle": 2,    # e.g. painted + bumper plate of a bus
        "vehicle_pad": 0.04,            # widen the vehicle box by this fraction before the search
        "min_aspect": 0.8,
        "max_aspect": 7.0,
        # Large vehicles: a "plate" above this fraction of the box height is a
        # banner / sticker (0 = top, 1 = bottom).
        "min_rel_y": 0.35,
        "large_types": ["BUS", "MINIBUS", "TRUCK", "LCV", "CAR", "SUV", "VAN"],
        "reject_dark_banners": True,
    },

    "quality": {
        # OCR only runs on crops that pass ALL of these.
        "min_width": 100,               # px, single-row plates
        "min_width_two_row": 60,        # px, two-row plates (bikes, autos)
        "min_height": 16,
        # Blur floor: Laplacian variance of the crop at 48 px height and unit
        # contrast. The scale depends on the camera (right readings: ~0.06-0.1
        # on cb7.mp4, ~1-2 on gtm.mp4), so the default only drops nearly
        # featureless crops; raise it per camera with tools/calibrate_quality.py.
        "min_sharpness": 0.03,
        "max_angle": 20.0,              # degrees of text tilt
        # Score (0-1) used to rank crops and weight votes.
        "good_width": 220,
        "good_sharpness": 1.5,
        # Once a track has a valid reading, a crop is only read if its score
        # is at least this share of the best crop that gave a valid reading.
        "reread_ratio": 0.8,
        # Evaluation only: also OCR the crops that fail the gate and write
        # them to reads.jsonl (they are NOT voted on). Used to calibrate the
        # thresholds above against ground truth.
        "calibrate": False,
    },

    "ocr": {
        "min_conf": 50.0,               # weaker readings are ignored
        "max_reads_per_track": 40,
        "two_row_max_aspect": 2.4,      # width/height below this may be a two-row plate
        "two_row_min_height": 24,       # px; shorter crops are not split into rows
        "confident_read_conf": 90.0,    # one reading this sure starts the 1 s clock
    },

    "vote": {
        # Provisional result (logged at once) when the vote has:
        "min_support": 2,               # readings within 1 character of the result
        "min_agreement": 0.6,           # weakest character position's winning share
        "min_mean_conf": 90.0,          # mean OCR confidence of the supporting readings
                                        # (gtm.mp4: 75 logged 2x more wrong plates)
        # When the track ends, a slightly weaker vote is still accepted.
        "final_min_support": 2,
        # OCR stops on a track once the vote is confident with this support.
        "stop_after_support": 6,
        # The state code is voted as a unit; readings of home_state count
        # this many times (a covered first letter makes TN look like MH/DL).
        "home_state_weight": 1.5,
    },

    "track": {
        "lost_seconds": 1.0,            # finalise a track not seen for this long
        "stitch_seconds": 1.5,          # a new id where an old one vanished = same vehicle
        "stitch_iou": 0.3,
        "stationary_seconds": 5.0,      # no movement for this long = parked: no OCR
        "stationary_move": 0.08,        # "no movement" = less than this x box height
        "min_travel": 0.3,              # must have moved this x box height to be logged
        "max_track_seconds": 600.0,     # finalise anything older (stuck tracks)
    },

    "events": {
        "dedupe_seconds": 300.0,        # same plate, same camera, this soon = same visit (a
                                        # vehicle may stop near the gate for minutes)
        "cross_camera_dedupe_seconds": 30.0,   # same plate on the other camera
        "log_unread": True,             # log vehicles whose plate could not be read
        "unread_min_seconds": 1.0,
        "unread_min_box_height": 250,   # px; only vehicles that came close
    },

    "output": {
        "dir": "outputs",
        "db": "anpr.db",                # inside output.dir
        "evidence": True,               # best plate crop + vehicle snapshot per event
        "csv_mirror": True,             # also append final events to register/<date>_anpr.csv
        "snapshot_max_width": 640,
        "debug_reads": False,           # reads.jsonl: every OCR reading (evaluation)
        "debug_tracks": False,          # best crop of EVERY track, read or not (evaluation)
    },

    "known_plates": "config/known_plates.txt",
    "home_state": "TN",                 # IN48.. / TM48.. -> TN48..; "" = off

    "latency": {
        "report_seconds": 30.0,         # print the p50/p95 table this often
        "window": 3000,                 # samples kept per stage for the rolling table
    },

    "display": {
        "enabled": "auto",              # auto = when a screen is available
        "max_size": "auto",
        "show_debug": False,
    },

    "stream": {
        "transport": "tcp",             # RTSP over tcp (reliable) or udp (lower latency, may tear)
        "decoder": "auto",              # auto / nvdec / hw / cpu
        "ffmpeg_path": "",              # ffmpeg binary for NVDEC ("" = search PATH)
        "open_timeout_s": 10.0,
        "read_timeout_s": 5.0,
        "reconnect_min_s": 1.0,
        "reconnect_max_s": 30.0,
        "webcam_width": 1920,
        "webcam_height": 1080,
        "webcam_fps": 30,
    },

    "supervisor": {
        "restart_min_s": 2.0,
        "restart_max_s": 60.0,
    },

    "cameras": [],
}

CAMERA_DEFAULTS = {
    "name": "",
    "source": "",               # rtsp://..., a video file, or a webcam number
    "enabled": True,
    "transport": None,          # None = stream.transport
    "decoder": None,            # None = stream.decoder
    # Reading zone: polygon of [x, y] points in 0-1 image coordinates.
    # Only vehicles whose bottom-centre is inside are read. [] = whole frame.
    "zone": [],
    # Virtual line [[x1, y1], [x2, y2]] (0-1 coordinates) for the direction.
    "line": [],
    # Which side of the line (walking from point 1 to point 2) vehicles come
    # FROM when they enter: "left" or "right".
    "entry_side": "left",
    # Fixed direction for a camera that only sees one way ("entry"/"exit"),
    # or "auto" (line crossing, else motion).
    "direction": "auto",
    # Without a line: image direction of motion that means entry
    # ("down" = towards the bottom of the picture).
    "motion_entry": "down",
    "meters_per_pixel": 0.0,    # rough speed in km/h when > 0 (at the road surface)
    "overrides": {},
}


class ConfigError(ValueError):
    pass


def _merge(base, extra, path=""):
    """Deep-merge extra into a copy of base. Keys must exist in base."""
    out = copy.deepcopy(base)
    for key, value in (extra or {}).items():
        where = f"{path}{key}"
        if key not in out:
            raise ConfigError(f"Unknown setting: {where}")
        if isinstance(out[key], dict) and key != "overrides":
            if not isinstance(value, dict):
                raise ConfigError(f"{where} must be a section (mapping)")
            out[key] = _merge(out[key], value, where + ".")
        else:
            out[key] = value
    return out


def resolve_path(path):
    if not path:
        return path
    path = os.path.expanduser(str(path))
    return path if os.path.isabs(path) else os.path.join(ROOT_DIR, path)


def parse_override(text):
    """'quality.min_width=90' -> {'quality': {'min_width': 90}} (YAML value)."""
    if "=" not in text:
        raise ConfigError(f"--set needs key=value, got {text!r}")
    key, raw = text.split("=", 1)
    value = yaml.safe_load(raw)
    out = cur = {}
    parts = key.strip().split(".")
    for p in parts[:-1]:
        cur[p] = {}
        cur = cur[p]
    cur[parts[-1]] = value
    return out


def load_config(path=None, overrides=()):
    """Defaults <- YAML file <- --set overrides. Returns a plain dict."""
    data = {}
    path = path or DEFAULT_CONFIG
    if path and os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    elif path != DEFAULT_CONFIG:
        raise ConfigError(f"Config file not found: {path}")

    cfg = _merge(DEFAULTS, data)
    for o in overrides:
        cfg = _merge(cfg, parse_override(o) if isinstance(o, str) else o)

    cameras = []
    for i, cam in enumerate(cfg.get("cameras") or []):
        if not isinstance(cam, dict):
            raise ConfigError(f"cameras[{i}] must be a mapping")
        cam = _merge(CAMERA_DEFAULTS, cam, f"cameras[{i}].")
        if not cam["name"]:
            cam["name"] = f"cam{i + 1}"
        cameras.append(cam)
    names = [c["name"] for c in cameras]
    if len(set(names)) != len(names):
        raise ConfigError(f"Camera names must be unique: {names}")
    cfg["cameras"] = cameras
    cfg["_path"] = path if os.path.isfile(path or "") else ""
    return cfg


def camera_config(cfg, camera):
    """Full settings for one camera: the global settings with the camera's
    overrides applied, plus cfg['camera'] = the camera entry."""
    merged = _merge({k: v for k, v in cfg.items() if k not in ("cameras", "_path")},
                    camera.get("overrides") or {})
    merged["camera"] = camera
    merged["_path"] = cfg.get("_path", "")
    return merged


def make_camera(name, source, **extra):
    """A camera entry for a source given on the command line."""
    return _merge(CAMERA_DEFAULTS, dict(name=name, source=source, **extra))


def resolve_device(requested="auto"):
    """(device for Ultralytics, 'cuda'|'cpu'). Falls back to the CPU with a
    warning when CUDA is asked for but not available."""
    import torch

    requested = str(requested or "auto").lower()
    has_cuda = torch.cuda.is_available()

    if requested == "cpu":
        return "cpu", "cpu"
    if requested in ("auto", "cuda", "gpu") or requested.startswith("cuda"):
        if has_cuda:
            index = 0
            if requested.startswith("cuda:"):
                index = int(requested.split(":", 1)[1])
            return index, "cuda"
        log.warning("CUDA GPU not available - running on the CPU. Expect it to be "
                    "far too slow for live use (and plate OCR is ~100x slower).")
        return "cpu", "cpu"
    raise ConfigError(f"Unknown device: {requested!r}")
