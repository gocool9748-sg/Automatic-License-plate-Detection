# Main gate on a Jetson Orin Nano

This guide covers installing the gate LPR on a **Jetson Orin Nano**
(JetPack 6), connecting the gate camera, and running it as a service that
starts on boot. Every vehicle that passes is classified and its plate read,
and it is logged once in the day's register with proof images.

```
IP camera (RTSP) ──► hardware decoder (GStreamer, NVDEC)
                       │
                       ├── vehicle model  (TensorRT FP16)  car / SUV / van / bike / auto / bus / minibus / LCV / truck
                       ├── plate detector (TensorRT FP16)  + plate search inside each vehicle
                       └── plate OCR      (ONNX Runtime + TensorRT FP16), same process
                              │
                              └── per-vehicle voting ──► outputs/register/<date>.csv + outputs/evidence/<date>/
```

Nothing in the pipeline is tied to the Jetson. The same code runs on the PC,
with `.pt` models and CUDA, which is how it is tested.

## 1. What runs where

| Part | File | On the Jetson | On a PC |
|---|---|---|---|
| Plate detector | `models/best.pt` | `models/best.engine` (TensorRT, built on the Jetson) | `.pt` (PyTorch CUDA) |
| Vehicle model (UVH-26, 14 Indian classes) | `models/uvh26_vehicle.pt` | `models/uvh26_vehicle.engine` | `.pt` |
| Plate OCR (Awiros PP-OCRv5) | `models/plate_ocr.onnx` | ONNX Runtime, TensorRT provider (engine cached in `models/trt_cache/`) | ONNX Runtime, CUDA provider |

The old Paddle OCR process is gone from the default path. Paddle on a
Jetson is hard to install, and the separate process only existed because
of a Windows DLL clash. `plate_ocr.onnx` gives **identical readings**: 51 of
51 saved plate crops gave the same text and confidence as Paddle.

## 2. Install (once)

1. Flash **JetPack 6.x** (Ubuntu 22.04, Python 3.10) with NVIDIA SDK
   Manager or the SD-card image.
2. Set the fastest power mode and fixed clocks:
   ```bash
   sudo nvpmodel -q            # list the modes; pick MAXN (or MAXN SUPER)
   sudo nvpmodel -m <id>
   sudo jetson_clocks
   ```
3. Install PyTorch, Ultralytics and ONNX Runtime for the Jetson. Use
   **one** of these two routes:
   - **Docker (easiest):** the Ultralytics JetPack 6 image already has the
     Jetson builds of PyTorch, TensorRT and ONNX Runtime:
     ```bash
     sudo docker pull ultralytics/ultralytics:latest-jetson-jetpack6
     sudo docker run -it --ipc=host --runtime=nvidia --network=host \
         -v /home/gate/LPR:/LPR ultralytics/ultralytics:latest-jetson-jetpack6
     ```
   - **Native:** follow the Ultralytics NVIDIA Jetson guide
     (https://docs.ultralytics.com/guides/nvidia-jetson/). It installs
     `ultralytics`, the Jetson `torch`/`torchvision` wheels and the Jetson
     `onnxruntime-gpu` wheel. Don't `pip install torch` or
     `onnxruntime-gpu` from PyPI: those builds have no Jetson GPU support.
4. Copy the project (with `models/` and `config/`) to `/home/gate/LPR`.
5. Check that the GPU paths are available:
   ```bash
   python3 -c "import torch; print(torch.cuda.is_available())"             # True
   python3 -c "import onnxruntime as o; print(o.get_available_providers())" # Tensorrt / CUDA listed
   python3 -c "import cv2; print([l.strip() for l in cv2.getBuildInformation().splitlines() if 'GStreamer' in l])"   # 'GStreamer: YES'
   ```
   If OpenCV has no GStreamer (e.g. a pip `opencv-python` hides JetPack's
   OpenCV), the camera still works through the software decoder, which
   uses more CPU.
   `pip uninstall opencv-python` brings back JetPack's GStreamer-enabled
   OpenCV.

## 3. Build the TensorRT engines (once, and after every model change)

```bash
cd /home/gate/LPR
python3 tools/export_jetson.py --benchmark
```

This builds `models/best.engine`, `models/uvh26_vehicle.engine` and the OCR
engine cache. It takes several minutes, and prints the time per model. A
TensorRT engine only runs on the device and JetPack version it was built
with: rebuild after a JetPack upgrade, and never copy `.engine` files
between machines. They are not in git.

## 4. Camera

Set the camera in the service file (or the environment):

| Variable | Example | Meaning |
|---|---|---|
| `LPR_CAMERA` | `rtsp://admin:pass@192.168.1.20:554/stream1` | IP camera main stream, or `0` for a USB camera |
| `LPR_CODEC` | `h264` / `h265` | what the camera sends (camera web page → video settings) |
| `LPR_HEADLESS` | `1` | no window (the service default) |

**Placement matters more than any software setting.** Aim for:

- **Plates at least ~120 px wide in the picture.** Below ~70 px, single-row
  plates read poorly and two-row plates (bikes, autos, many car rear plates)
  can't be read reliably. In `gate_sample.mp4` the two-row plate
  `TN 48 / AJ 2072` is only 63 px wide and is read as `TN48A1072`. Use the
  camera's optical zoom on the lane rather than a wide view of the road.
- One lane per camera, aimed where vehicles slow down (speed breaker,
  boom barrier), and less than ~30° off straight-on.
- Fast shutter (1/500 s or faster) against motion blur, and IR or white
  light at night. In IR (black-and-white) mode the plate *type* column
  stays empty, because plate colours can't be seen, but plates are still
  read.
- No parking area in view: a vehicle standing in the picture is read the
  whole time (it is logged again only after `REPEAT_LOG_AFTER`, 5 min).

## 5. Run

Try it in a terminal first (a window opens if a screen is attached):

```bash
LPR_CAMERA="rtsp://..." python3 gate.py
```

Then install the service, so it starts on boot and restarts after a crash:

```bash
nano deploy/lpr-gate.service            # set User, paths, LPR_CAMERA
sudo cp deploy/lpr-gate.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now lpr-gate
journalctl -u lpr-gate -f               # live log: plates, [STATUS], [PROFILE]
```

Every 30 s the log prints a `[STATUS]` line (detection fps, vehicles
logged), and every 5 s a `[PROFILE]` line showing where the time goes.

## 6. Output

| Path | What |
|---|---|
| `outputs/register/<date>.csv` | one row per vehicle: `date, time, plate, plate_type, vehicle, confidence, bus, in_fleet, plate_image, vehicle_image, video_time` |
| `outputs/evidence/<date>/` | sharpest plate crop and vehicle snapshot per row |
| `outputs/dataset/` | hard cases for retraining: `low_confidence/`, `unreadable/`, `two_row/` |
| `outputs/test_runs/<video>_<time>/` | everything from a run on a video file (never mixed with the real register) |

- **`vehicle`:** CAR, SUV, VAN, BIKE, AUTO, BUS, MINIBUS, LCV, TRUCK or OTHER.
  Bicycles are detected but have no plate, so they are not logged.
- **`plate_type`:** PRIVATE (white), COMMERCIAL (yellow), EV / EV-COMMERCIAL
  (green), RENTAL (black with yellow text), TEMPORARY (red) or BHARAT
  (BH series).

## 7. If it is too slow

The `[PROFILE]` line shows which step to tune. In order of effect:

1. `ROI_MAX_VEHICLES` (gate.py, default 2) → 1. This is the plate search
   inside vehicles, the slowest step when many vehicles are in view.
2. `VEHICLE_INFER_EVERY_N_FRAMES` 2 → 3.
3. A smaller plate detector input: `YOLO_IMGSZ = ROI_UPSCALE_WIDTH = 960`
   in gate.py, then rebuild the engines with
   `python3 tools/export_jetson.py --force --plate-imgsz 960`. This only
   works if plates stay large in the picture (see §4).
4. Camera substream at 1280×720, again only if plates stay ≥ 100 px wide.

These numbers have not been measured on an Orin Nano yet: run
`tools/export_jetson.py --benchmark` and watch `[PROFILE]` on the device
before changing anything.

## 8. Swapping a model

Every model is a file plus a setting, so a better model is a drop-in:

- **Plate detector:** any single-class Ultralytics YOLO model (YOLOv8 or
  YOLO11). Replace `models/best.pt` (or set `YOLO_WEIGHTS`), then run
  `tools/export_jetson.py --force`.
- **Vehicle model:** any Ultralytics detector. Set `VEHICLE_WEIGHTS`, then
  map its class names to register types in `VEHICLE_CLASS_MAP`
  (`src/lpr.py`). At startup it warns about class names that are not
  mapped.
- **Plate OCR:** any CTC text recogniser exported to ONNX with input
  `[N, 3, 48, 320]` and output `[N, T, classes]`, with `config/en_dict.txt`
  as its character list. Set `OCR_ONNX_MODEL`. A fine-tuned Awiros/PaddleOCR
  model is re-exported with `tools/export_ocr_onnx.py`
  (`requirements-export.txt`).

See [RETRAINING.md](RETRAINING.md) for training the models on footage from
your own gate.
