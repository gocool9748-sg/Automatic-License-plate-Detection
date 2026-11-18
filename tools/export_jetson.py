"""Build the TensorRT engines for the gate pipeline - run this ON the Jetson.

    python3 tools/export_jetson.py               # all models, FP16
    python3 tools/export_jetson.py --benchmark   # also time each model

TensorRT engines only run on the GPU + TensorRT version they were built
with, so build them on the Jetson itself (and again after a JetPack
upgrade). It writes:

    models/best.engine            plate detector    (from best.pt)
    models/uvh26_vehicle.engine   vehicle detector  (from uvh26_vehicle.pt)
    models/trt_cache/             plate OCR engine  (from plate_ocr.onnx)

The pipeline picks the .engine files up automatically (PREFER_EXPORTED_MODELS
in src/lpr.py). Delete them to go back to the .pt models.

Swapping a detector for a new one (e.g. a retrained plate model)? Copy the
new .pt over the old one (or point YOLO_WEIGHTS / VEHICLE_WEIGHTS at it) and
run this again.
"""

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))


def export_detector(pt_path, imgsz, args):
    from ultralytics import YOLO

    if not os.path.isfile(pt_path):
        print(f"[SKIP] {pt_path} not found")
        return None

    engine = os.path.splitext(pt_path)[0] + ".engine"
    if os.path.isfile(engine) and not args.force:
        print(f"[KEEP] {engine} exists (use --force to rebuild)")
        return engine

    print(f"[BUILD] {os.path.basename(pt_path)} -> TensorRT FP16, imgsz {imgsz} "
          "(this takes several minutes on a Jetson)")
    out = YOLO(pt_path).export(
        format="engine", imgsz=imgsz, half=True, device=0,
        workspace=args.workspace, verbose=False,
    )
    print(f"[DONE] {out}")
    return str(out)


def benchmark_detector(path, imgsz, runs=50):
    import numpy as np
    from ultralytics import YOLO

    model = YOLO(path, task="detect")
    frame = np.random.randint(0, 255, (1080, 1920, 3), np.uint8)
    for _ in range(5):
        model.predict(frame, imgsz=imgsz, device=0, verbose=False)
    t = time.perf_counter()
    for _ in range(runs):
        model.predict(frame, imgsz=imgsz, device=0, verbose=False)
    ms = (time.perf_counter() - t) / runs * 1000
    print(f"[BENCH] {os.path.basename(path)} @ {imgsz}: {ms:.1f} ms / frame")


def build_ocr(args):
    import numpy as np
    from ocr_engine import OnnxPlateOCR, INPUT_H, INPUT_W

    import lpr

    if not os.path.isfile(lpr.OCR_ONNX_MODEL):
        print(f"[SKIP] {lpr.OCR_ONNX_MODEL} not found - make it on a PC with "
              "tools/export_ocr_onnx.py and copy it to models/")
        return

    print("[BUILD] plate OCR -> TensorRT FP16 engine cache "
          "(first time only, several minutes)")
    ocr = OnnxPlateOCR(lpr.OCR_ONNX_MODEL, device="trt")
    print(f"[OCR] provider: {ocr.provider}")

    rows = [np.zeros((INPUT_H, INPUT_W, 3), np.uint8)]
    for n in (1, 2, 4, 8):          # touch every batch size in the profile
        ocr.read_rows(rows * n)

    if args.benchmark:
        for n in (1, 2, 4):
            t = time.perf_counter()
            for _ in range(30):
                ocr.read_rows(rows * n)
            ms = (time.perf_counter() - t) / 30 * 1000
            print(f"[BENCH] plate OCR batch {n}: {ms:.1f} ms")


def main():
    p = argparse.ArgumentParser(description="Build TensorRT engines on the Jetson.")
    p.add_argument("--force", action="store_true", help="rebuild existing engines")
    p.add_argument("--benchmark", action="store_true", help="time each model")
    p.add_argument("--workspace", type=float, default=2.0,
                   help="TensorRT workspace in GB (Orin Nano: 2)")
    p.add_argument("--plate-imgsz", type=int, default=None)
    p.add_argument("--vehicle-imgsz", type=int, default=None)
    args = p.parse_args()

    import lpr

    plate_imgsz = args.plate_imgsz or lpr.YOLO_IMGSZ
    vehicle_imgsz = args.vehicle_imgsz or lpr.VEHICLE_IMGSZ

    if plate_imgsz != lpr.ROI_UPSCALE_WIDTH:
        print(f"[NOTE] The plate engine is fixed at {plate_imgsz}px; the ROI "
              f"search (ROI_UPSCALE_WIDTH={lpr.ROI_UPSCALE_WIDTH}) will use it too.")

    plate = export_detector(lpr.YOLO_WEIGHTS, plate_imgsz, args)
    vehicle = export_detector(lpr.VEHICLE_WEIGHTS, vehicle_imgsz, args)
    build_ocr(args)

    if args.benchmark:
        if plate:
            benchmark_detector(plate, plate_imgsz)
        if vehicle:
            benchmark_detector(vehicle, vehicle_imgsz)

    print("\nDone. Start the gate with:  python3 gate.py")


if __name__ == "__main__":
    main()
