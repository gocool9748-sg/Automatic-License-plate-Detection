"""Model wrappers: vehicle tracker, plate detector, plate OCR.

What is used (found in the repo, see README):
    vehicle  models/uvh26_vehicle.pt  YOLO11s trained on UVH-26 (14 Indian
             vehicle classes), tracked with Ultralytics ByteTrack
    plate    models/best.pt           single-class YOLO plate detector
    OCR      models/plate_ocr.onnx    Awiros PP-OCRv5 (SVTR) recogniser,
             exported to ONNX, run with ONNX Runtime (src/ocr_engine.py)

TensorRT: when models/<name>.engine exists next to the .pt (built on this
machine by tools/export_tensorrt.py) it is used instead. The plain PyTorch
weights remain the fallback.
"""

import logging
import os

import cv2
import numpy as np

import lpr
from ocr_engine import OnnxPlateOCR, join_rows, split_rows

log = logging.getLogger("anpr.models")


def resolve_model(path, prefer_tensorrt=True):
    if prefer_tensorrt and path.endswith(".pt"):
        engine = os.path.splitext(path)[0] + ".engine"
        if os.path.isfile(engine):
            return engine
    return path


def precision_kwargs(path, half, device_kind):
    """FP16 argument for PyTorch weights on a GPU (an engine has its own)."""
    if not half or device_kind != "cuda" or not path.endswith(".pt"):
        return {}
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT
        if "quantize" in DEFAULT_CFG_DICT:
            return {"quantize": 16}
    except Exception:
        pass
    return {"half": True}


class VehicleTracker:
    """YOLO vehicle detector + ByteTrack. One instance per camera (the
    tracker state lives in the model object)."""

    def __init__(self, cfg, device, device_kind):
        from ultralytics import YOLO

        vcfg = cfg["vehicle"]
        self.path = resolve_model(_abs(cfg["models"]["vehicle"]), cfg["models"]["prefer_tensorrt"])
        self.model = YOLO(self.path, task="detect")
        self.names = self.model.names
        self.device = device
        self.kw = dict(
            conf=vcfg["conf"], iou=vcfg["iou"], imgsz=vcfg["imgsz"], device=device,
            max_det=vcfg["max_det"], agnostic_nms=True, verbose=False,
            **precision_kwargs(self.path, cfg["half"], device_kind),
        )
        self.tracker_cfg = _abs(vcfg["tracker"])
        unmapped = [n for n in self.names.values() if str(n) not in lpr.VEHICLE_CLASS_MAP]
        if unmapped:
            log.warning("vehicle classes not in VEHICLE_CLASS_MAP (logged as OTHER): %s", unmapped)
        log.info("vehicle model %s", self.path)

    def warmup(self, shape=(1080, 1920, 3)):
        dummy = np.zeros(shape, np.uint8)
        self.model.predict(dummy, **self.kw)

    def track(self, frame):
        """-> [(track_id, (x1, y1, x2, y2), vehicle_type, conf)]"""
        r = self.model.track(frame, persist=True, tracker=self.tracker_cfg, **self.kw)[0]
        out = []
        if r.boxes is None or r.boxes.id is None:
            return out
        xyxy = r.boxes.xyxy.cpu().numpy()
        ids = r.boxes.id.int().cpu().numpy()
        cls = r.boxes.cls.int().cpu().numpy()
        conf = r.boxes.conf.cpu().numpy()
        h, w = frame.shape[:2]
        for (x1, y1, x2, y2), tid, c, p in zip(xyxy, ids, cls, conf):
            x1, y1 = max(0.0, float(x1)), max(0.0, float(y1))
            x2, y2 = min(float(w - 1), float(x2)), min(float(h - 1), float(y2))
            if x2 <= x1 or y2 <= y1:
                continue
            out.append((int(tid), (x1, y1, x2, y2),
                        lpr.map_vehicle_class(self.names[int(c)]), float(p)))
        return out


class PlateDetector:
    """Plate detector run on a batch of vehicle crops."""

    def __init__(self, cfg, device, device_kind):
        from ultralytics import YOLO

        pcfg = cfg["plate"]
        self.path = resolve_model(_abs(cfg["models"]["plate"]), cfg["models"]["prefer_tensorrt"])
        self.model = YOLO(self.path, task="detect")
        self.grayscale = pcfg["grayscale"]
        # A TensorRT engine has a maximum batch size (tools/export_tensorrt.py
        # builds the plate engine for up to 8 crops).
        self.max_batch = 8 if self.path.endswith(".engine") else 32
        self.kw = dict(
            conf=pcfg["conf"], imgsz=pcfg["imgsz"], device=device, max_det=8, verbose=False,
            **precision_kwargs(self.path, cfg["half"], device_kind),
        )
        log.info("plate model %s", self.path)

    def warmup(self):
        blank = np.zeros((480, 640, 3), np.uint8)
        try:
            self.model.predict([blank] * 2, **self.kw)
        except Exception as e:
            if not self.path.endswith(".engine"):
                raise
            # An engine built for batch 1 (e.g. by tools/export_jetson.py).
            log.warning("plate engine does not take batches (%s) - one crop per call; rebuild "
                        "it with tools/export_tensorrt.py for batching", e)
            self.max_batch = 1
            self.model.predict(blank, **self.kw)

    def detect(self, crops):
        """[crop] -> [[(x1, y1, x2, y2, conf)] in crop pixels]"""
        if not crops:
            return []
        images = [lpr.to_gray3(c) if self.grayscale else c for c in crops]
        out = []
        for i in range(0, len(images), self.max_batch):
            for r in self.model.predict(images[i:i + self.max_batch], **self.kw):
                dets = []
                if r.boxes is not None and len(r.boxes):
                    for (x1, y1, x2, y2), p in zip(r.boxes.xyxy.cpu().numpy(),
                                                   r.boxes.conf.cpu().numpy()):
                        dets.append((float(x1), float(y1), float(x2), float(y2), float(p)))
                out.append(dets)
        return out


class PlateOCR:
    """Reads plate crops in ONE batched OCR call per frame.

    Variants per crop:
        single-row plate   enhanced crop, raw crop
        two-row plate      the above, plus the two rows read separately
                           (top, then bottom, texts joined) and the two rows
                           put side by side and read as one line
    Each variant's text is normalised to a valid Indian plate (look-alike
    characters fixed only where the position must be a letter / digit); the
    most confident valid one is the crop's reading.
    """

    # ONNX Runtime's CUDA provider re-plans every convolution whenever the
    # input shape differs from the previous call of that session: measured
    # ~410 ms on the RTX 4050, even when going back to a batch size it has
    # seen before. So each batch size gets its OWN session, which then
    # always sees the same shape (steady state: 1 crop 5 ms, 4 crops 12 ms,
    # 8 crops 21 ms). Batches are padded up to the next size.
    BUCKETS = (1, 4, 8)

    def __init__(self, cfg):
        ocfg = cfg["ocr"]
        path, device = _abs(cfg["models"]["ocr"]), cfg["models"]["ocr_device"]
        self.engines = {n: OnnxPlateOCR(path, device=device) for n in self.BUCKETS}
        self.engine = self.engines[self.BUCKETS[-1]]
        self.provider = self.engine.provider
        self.two_row_max_aspect = ocfg["two_row_max_aspect"]
        self.two_row_min_height = ocfg["two_row_min_height"]
        log.info("plate OCR on %s", self.provider)
        if self.provider == "CPUExecutionProvider":
            log.warning("plate OCR is running on the CPU - it will be very slow")

    def warmup(self):
        blank = np.zeros((48, 320, 3), np.uint8)
        for n, engine in self.engines.items():
            for _ in range(2):
                engine.read_rows([blank] * n)

    def _read_rows(self, images):
        out = []
        top = self.BUCKETS[-1]
        for i in range(0, len(images), top):
            chunk = images[i:i + top]
            size = next(b for b in self.BUCKETS if b >= len(chunk))
            pad = [chunk[-1]] * (size - len(chunk))
            out.extend(self.engines[size].read_rows(chunk + pad)[:len(chunk)])
        return out

    def variants(self, crop):
        """[(kind, [row images])] - one entry per way of reading the crop."""
        out = [("enhanced", [lpr.enhance_plate_for_ocr(crop)]), ("raw", [crop])]
        h, w = crop.shape[:2]
        if w / float(max(h, 1)) < self.two_row_max_aspect and h >= self.two_row_min_height:
            rows = split_rows(crop)
            if rows:
                out.append(("rows", [lpr.enhance_plate_for_ocr(r) for r in rows]))
                out.append(("joined", [lpr.enhance_plate_for_ocr(join_rows(rows))]))
        return out

    def read(self, crops):
        """[crop] -> [dict(text, conf, raw, kind, junk)]; text '' = no valid plate."""
        plans = [self.variants(c) for c in crops]
        flat = [im for plan in plans for _k, ims in plan for im in ims]
        results = self._read_rows(flat) if flat else []
        out, i = [], 0
        for plan in plans:
            best = dict(text="", conf=0.0, raw="", kind="", junk=False)
            for kind, ims in plan:
                parts = results[i:i + len(ims)]
                i += len(ims)
                raw = "".join(t for t, _c in parts)
                lengths = [max(len(lpr.clean_text(t)), 1) for t, _c in parts]
                conf = sum(c * n for (_t, c), n in zip(parts, lengths)) / float(sum(lengths))
                if lpr.is_junk_text(raw):
                    if any(wd in lpr.clean_text(raw) for wd in lpr.BANNER_OCR_WORDS):
                        best["junk"] = True
                    continue
                text = lpr.normalize_plate(raw)
                if text and conf > best["conf"]:
                    best.update(text=text, conf=conf, raw=raw, kind=kind)
                elif not best["raw"]:
                    best["raw"] = raw
            out.append(best)
        return out


def _abs(path):
    from .config import resolve_path
    return resolve_path(path)
