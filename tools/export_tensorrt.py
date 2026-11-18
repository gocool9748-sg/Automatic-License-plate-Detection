"""Build TensorRT FP16 engines for anpr.py on THIS machine (lab PC or dev PC).

    python tools/export_tensorrt.py            # vehicle + plate detectors
    python tools/export_tensorrt.py --force    # rebuild

Needs the TensorRT Python package for your CUDA version, e.g.
    pip install --extra-index-url https://pypi.nvidia.com tensorrt-cu12
An engine only runs on the GPU model + TensorRT version it was built with,
so build it on the lab computer itself (and again after a driver /
TensorRT upgrade). It writes next to the .pt files:

    models/uvh26_vehicle.engine   vehicle detector, batch 1, imgsz = vehicle.imgsz
    models/best.engine            plate detector, dynamic batch 1-8 (vehicle crops),
                                  imgsz = plate.imgsz

anpr.py uses them automatically (models.prefer_tensorrt: true); delete them
to go back to PyTorch. The image sizes must match config/anpr.yaml.
"""

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))


def build(pt, imgsz, batch, dynamic, force):
    from ultralytics import YOLO

    engine = os.path.splitext(pt)[0] + ".engine"
    if os.path.isfile(engine) and not force:
        print(f"[KEEP] {engine} (use --force to rebuild)")
        return engine
    print(f"[BUILD] {os.path.basename(pt)} -> TensorRT FP16, imgsz {imgsz}, batch {batch}"
          f"{' (dynamic)' if dynamic else ''}")
    t = time.time()
    out = YOLO(pt).export(format="engine", imgsz=imgsz, half=True, device=0, batch=batch,
                          dynamic=dynamic, workspace=4, verbose=False)
    print(f"[DONE] {out} in {time.time() - t:.0f} s")
    return str(out)


def bench(path, imgsz, batch, runs=50):
    import numpy as np
    import torch
    from ultralytics import YOLO

    m = YOLO(path, task="detect")
    imgs = [np.random.randint(0, 255, (720, 1280, 3), np.uint8)] * batch
    for _ in range(5):
        m.predict(imgs, imgsz=imgsz, device=0, verbose=False)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(runs):
        m.predict(imgs, imgsz=imgsz, device=0, verbose=False)
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / runs * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--benchmark", action="store_true")
    args = ap.parse_args()

    from gate_anpr.config import load_config, resolve_path

    import torch
    if not torch.cuda.is_available():
        sys.exit("TensorRT needs an NVIDIA GPU (torch.cuda.is_available() is False).")

    cfg = load_config(args.config)
    vehicle = resolve_path(cfg["models"]["vehicle"])
    plate = resolve_path(cfg["models"]["plate"])
    v_engine = build(vehicle, cfg["vehicle"]["imgsz"], 1, False, args.force)
    p_engine = build(plate, cfg["plate"]["imgsz"], 8, True, args.force)

    if args.benchmark:
        for name, pt, eng, imgsz, batch in (
                ("vehicle", vehicle, v_engine, cfg["vehicle"]["imgsz"], 1),
                ("plate x4", plate, p_engine, cfg["plate"]["imgsz"], 4)):
            print(f"{name:<9} PyTorch {bench(pt, imgsz, batch):6.1f} ms | "
                  f"TensorRT {bench(eng, imgsz, batch):6.1f} ms")


if __name__ == "__main__":
    main()
