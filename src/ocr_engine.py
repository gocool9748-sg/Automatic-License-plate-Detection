"""Plate OCR on ONNX Runtime - no Paddle, no separate process.

The Awiros plate recogniser (PP-OCRv5 SVTR_HGNet) is exported once to
models/plate_ocr.onnx (tools/export_ocr_onnx.py). This module reads plates
with it on any machine:

  * Jetson Orin Nano: ONNX Runtime with the TensorRT provider (FP16, the
    engine is built once and cached in models/trt_cache/), else CUDA.
  * PC with an NVIDIA GPU: CUDA provider (onnxruntime-gpu), else CPU.

It can also cut a TWO-ROW plate (motorcycles, autos, trucks, tractors) into
its top and bottom row and put them side by side as one line (join_rows).
The recogniser already reads many two-row plates as a whole, so lpr.py uses
this only as a fallback when the whole plate gives no valid reading.

Only numpy, OpenCV and onnxruntime are imported here (no torch / Paddle), so
it is safe to import next to PyTorch on Windows and is cheap to unit-test.
"""

import os

import cv2
import numpy as np

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SRC_DIR)

DEFAULT_MODEL = os.path.join(ROOT_DIR, "models", "plate_ocr.onnx")
DEFAULT_DICT = os.path.join(ROOT_DIR, "config", "en_dict.txt")
DEFAULT_TRT_CACHE = os.path.join(ROOT_DIR, "models", "trt_cache")

INPUT_H = 48
INPUT_W = 320

# A plate crop narrower than this (width / height) may hold two rows of
# text. Single-row Indian plates are ~4:1 (500x120 mm); two-row plates are
# ~2:1 (bikes, 200x100 mm) or ~1.7:1 (rear plates of autos/trucks/cars).
TWO_ROW_MAX_ASPECT = 2.4


# ------------------------------------------------------------
# Pre / post processing (identical to the Paddle worker)
# ------------------------------------------------------------

def load_charset(dict_path=DEFAULT_DICT):
    """CTC classes: index 0 = blank, then the dictionary, then a space."""
    with open(dict_path, "r", encoding="utf-8") as f:
        chars = [line.rstrip("\r\n") for line in f if line.rstrip("\r\n")]
    return ["<blank>"] + chars + [" "]


def preprocess_row(img_bgr):
    """BGR crop of one text row -> float32 [3, 48, 320] in [-1, 1].
    Height is scaled to 48 keeping the aspect ratio, then the right side is
    padded with black (exactly what the model was trained with)."""
    if img_bgr is None or img_bgr.size == 0:
        raise ValueError("Empty image.")

    if img_bgr.ndim == 2:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)

    h, w = img_bgr.shape[:2]
    new_w = max(1, min(int(w * (INPUT_H / float(h))), INPUT_W))
    resized = cv2.resize(img_bgr, (new_w, INPUT_H), interpolation=cv2.INTER_LINEAR)

    out = np.zeros((INPUT_H, INPUT_W, 3), np.uint8)
    out[:, :new_w] = resized

    x = out.astype(np.float32) / 255.0
    x = (x - 0.5) / 0.5
    return x.transpose(2, 0, 1)


def ctc_decode(probs, charset):
    """[N, T, C] softmax output -> [(text, confidence 0-100)]. Greedy CTC:
    best class per step, repeats merged, blanks dropped. Confidence is the
    mean probability of the kept characters (as in PaddleOCR)."""
    results = []
    best = probs.argmax(axis=2)
    best_p = probs.max(axis=2)

    for idx, p in zip(best, best_p):
        keep = np.ones(len(idx), bool)
        keep[1:] = idx[1:] != idx[:-1]
        keep &= idx != 0

        text = "".join(charset[i] for i in idx[keep] if i < len(charset))
        conf = float(p[keep].mean()) * 100.0 if keep.any() else 0.0
        results.append((text.strip().upper(), conf))

    return results


# ------------------------------------------------------------
# Two-row plates
# ------------------------------------------------------------

def text_mask(gray):
    """Binary mask of the characters, whatever the plate colours are (dark
    text on white/yellow, light text on green/black/red). The text is the
    minority class after Otsu."""
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    mask = th > 0
    if mask.mean() > 0.5:
        mask = ~mask
    return mask


def find_row_split(img_bgr):
    """Row index between the two text rows of a square plate, or None if
    the crop doesn't look like two rows of text."""
    if img_bgr is None or img_bgr.size == 0:
        return None

    h, w = img_bgr.shape[:2]
    if h < 16 or w < 16 or w / float(h) > TWO_ROW_MAX_ASPECT:
        return None

    gray = img_bgr if img_bgr.ndim == 2 else cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (max(32, int(64 * w / float(h))), 64), interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    gw = gray.shape[1]
    mask = text_mask(gray)[:, int(0.08 * gw): int(0.92 * gw)]  # ignore the frame edges
    profile = mask.mean(axis=1)
    profile = np.convolve(profile, np.ones(3) / 3.0, mode="same")

    lo, hi = int(0.30 * 64), int(0.70 * 64)
    valley = lo + int(np.argmin(profile[lo:hi]))

    top_peak = profile[:valley].max() if valley > 0 else 0.0
    bottom_peak = profile[valley:].max()
    floor = profile[valley]

    # Both halves need real text, and the gap between them must be clearly
    # emptier than the text rows.
    if min(top_peak, bottom_peak) < 0.12:
        return None
    if floor > 0.40 * min(top_peak, bottom_peak):
        return None

    # Cut in the MIDDLE of the empty band between the rows, so neither row
    # keeps fragments of the other.
    limit = floor + 0.25 * (min(top_peak, bottom_peak) - floor)
    start = end = valley
    while start > 0 and profile[start - 1] <= limit:
        start -= 1
    while end < 63 and profile[end + 1] <= limit:
        end += 1

    return int(round((start + end + 1) / 2.0 * h / 64.0))


def split_rows(img_bgr):
    """[top, bottom] crops of a two-row plate, or None for a single-row
    plate."""
    split = find_row_split(img_bgr)
    if split is None:
        return None

    top = img_bgr[:split]
    bottom = img_bgr[split:]

    if top.shape[0] < 8 or bottom.shape[0] < 8:
        return None
    return [top, bottom]


def join_rows(rows):
    """Put the rows of a two-row plate side by side (top row first), so the
    one-line recogniser sees a normal single-line plate: "TN 48 / AJ 2072"
    -> "TN 48 AJ 2072". Tested on a real 63 px wide two-row plate, this read
    far better than reading each row on its own."""
    h = max(r.shape[0] for r in rows)
    resized = [
        cv2.resize(r, (max(1, int(round(r.shape[1] * h / float(r.shape[0])))), h),
                   interpolation=cv2.INTER_CUBIC)
        for r in rows
    ]
    # A small gap in the plate's own background colour between the rows.
    bg = np.median(resized[0].reshape(-1, resized[0].shape[-1]), axis=0)
    gap = np.empty((h, max(2, h // 4), resized[0].shape[-1]), resized[0].dtype)
    gap[:] = bg.astype(resized[0].dtype)
    return np.hstack([resized[0], gap] + resized[1:])


# ------------------------------------------------------------
# ONNX Runtime engine
# ------------------------------------------------------------

def provider_chains(device="auto", trt_cache=DEFAULT_TRT_CACHE):
    """ONNX Runtime provider lists to try, fastest first. A provider that is
    compiled in but can't start (e.g. TensorRT libraries missing on a PC)
    makes ONNX Runtime drop to the CPU, so each chain is tried on its own."""
    import onnxruntime as ort

    available = ort.get_available_providers()
    trt = (
        "TensorrtExecutionProvider",
        {
            "trt_fp16_enable": True,
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": trt_cache,
            # one optimisation profile for batches of 1-8 plate rows
            "trt_profile_min_shapes": f"x:1x3x{INPUT_H}x{INPUT_W}",
            "trt_profile_opt_shapes": f"x:4x3x{INPUT_H}x{INPUT_W}",
            "trt_profile_max_shapes": f"x:8x3x{INPUT_H}x{INPUT_W}",
        },
    )
    chains = []

    # "auto" only tries TensorRT on a Jetson (JetPack ships it); a PC needs
    # the TensorRT libraries installed separately, so ask for it with "trt".
    want_trt = device == "trt" or (
        device in ("auto", "gpu") and os.path.isfile("/etc/nv_tegra_release")
    )

    if want_trt and "TensorrtExecutionProvider" in available:
        chains.append([trt, "CUDAExecutionProvider", "CPUExecutionProvider"])
    if device in ("auto", "gpu", "trt", "cuda") and "CUDAExecutionProvider" in available:
        chains.append(["CUDAExecutionProvider", "CPUExecutionProvider"])
    chains.append(["CPUExecutionProvider"])
    return chains


def _provider_name(p):
    return p[0] if isinstance(p, tuple) else p


class OnnxPlateOCR:
    """Reads batches of plate-row images with the exported Awiros model."""

    MAX_BATCH = 8

    def __init__(self, model_path=DEFAULT_MODEL, dict_path=DEFAULT_DICT,
                 device="auto", threads=0):
        import onnxruntime as ort

        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"OCR model not found: {model_path}. "
                "Create it with: python tools/export_ocr_onnx.py"
            )

        self.charset = load_charset(dict_path)

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads:
            opts.intra_op_num_threads = threads

        self.session = None
        chains = provider_chains(device)

        for chain in chains:
            if "TensorrtExecutionProvider" in map(_provider_name, chain):
                os.makedirs(DEFAULT_TRT_CACHE, exist_ok=True)
            # Quiet: a provider that fails to start is expected on some
            # machines; the next chain is tried.
            opts.log_severity_level = 3 if chain is not chains[-1] else 2
            try:
                session = ort.InferenceSession(
                    model_path, sess_options=opts, providers=chain
                )
            except Exception:
                continue
            if session.get_providers()[0] == _provider_name(chain[0]):
                self.session = session
                break

        if self.session is None:
            raise RuntimeError("ONNX Runtime could not start any provider.")

        self.input_name = self.session.get_inputs()[0].name
        self.provider = self.session.get_providers()[0]

    def read_rows(self, images):
        """[BGR row image] -> [(text, confidence 0-100)], same order."""
        if not images:
            return []

        out = []
        for i in range(0, len(images), self.MAX_BATCH):
            batch = np.stack([preprocess_row(im) for im in images[i:i + self.MAX_BATCH]])
            probs = self.session.run(None, {self.input_name: batch})[0]
            out.extend(ctc_decode(probs, self.charset))
        return out

    def warmup(self):
        self.read_rows([np.zeros((INPUT_H, INPUT_W, 3), np.uint8)] * 2)
