# Automatic License Plate Detection (Indian ANPR)

Real-time automatic number plate recognition for Indian vehicles, built for
a main gate. Every vehicle that passes is classified (car, SUV, van, bike,
auto, bus, minibus, LCV, truck), its plate is read, and it is logged once in
a daily register with proof images. It runs on a PC with an NVIDIA GPU and on
a **Jetson Orin Nano** ([docs/JETSON.md](docs/JETSON.md)).

## Main gate service: `anpr.py` (start here)

The gate setup (two RTSP cameras → fibre → one lab computer with an NVIDIA
GPU) runs **`anpr.py`**: vehicle tracking (ByteTrack), plate search inside
each tracked vehicle, OCR only on good crops, character voting per vehicle,
one SQLite record per vehicle visit, per-stage latency (p50/p95), one
process per camera with automatic restart and stream reconnect.

```bash
python anpr.py                           # all cameras in config/anpr.yaml (service mode)
python anpr.py --camera gate_in          # one camera with the on-screen view
python anpr.py --video videos/gtm.mp4    # test on a recording, played like a live camera
python tools/evaluate.py --truth tests/data/gtm_truth.txt --anpr <run folder>
```

Settings are in `config/anpr.yaml`; install as a service with
`deploy/install_linux.sh` (systemd) or `deploy/install_windows.ps1` (Task
Scheduler). Design, measurements and evaluation:
**[docs/ANPR.md](docs/ANPR.md)**.

The rest of this README describes the earlier single-camera pipeline
(`src/lpr.py`, launched by `webcam.py`, `videotest.py` and `gate.py`), which
still works (one shared fix: teal EV plates are now "green"); `anpr.py` reuses its plate-format rules, OCR
pre-processing and drawing helpers.

## How it works (earlier pipeline, `src/lpr.py`)

```
camera / video frame
   ├── UVH-26 vehicle model (uvh26_vehicle.pt)        → vehicle boxes + type, tracked
   ├── YOLO plate detector (best.pt) + ByteTrack       → plate crops per track
   │     + plate search in the lower part of each vehicle (bikes and autos too)
   │       └── sharpest crop → plate OCR (plate_ocr.onnx, ONNX Runtime, same process)
   │             └── Indian-format correction + per-character voting → stable plate
   └── one entry per vehicle → register + proof images (+ hard cases for retraining)
```

- **Every plate format:** `AA 00 AAA 0000`, 1-digit RTO codes (Delhi) and
  BH series (`22 BH 1234 AA`). Common OCR mix-ups (`0/O`, `1/I`, `8/B`, …)
  are fixed by position, and stray characters are dropped.
- **Two-row plates** (bikes, autos, car rear plates): the OCR reads most of
  them whole. When it can't, the two rows are put side by side and read as
  one line.
- **Plate type** from the plate colours: PRIVATE (white), COMMERCIAL
  (yellow), EV (green), RENTAL (black with yellow text), TEMPORARY (red),
  BHARAT (BH series).
- **Temporal voting:** all readings of one vehicle are pooled across tracker
  IDs, so one bad frame doesn't change the result, and a vehicle is logged
  once. A few weak readings from far away never beat the strong reading of
  the same vehicle.
- **Plate OCR on ONNX Runtime:** the Awiros PP-OCRv5 recogniser was exported
  to `models/plate_ocr.onnx`. It gives the same readings as Paddle (51 of 51
  test crops identical), runs in the same process as YOLO, and uses
  TensorRT on the Jetson. The old Paddle worker is still available
  (`OCR_BACKEND = "paddle"`).

## Project layout

```
LPR/
├── gate.py                   run this: MAIN GATE (Jetson / gate PC, IP camera, headless)
├── webcam.py                 run this: live webcam (desktop testing)
├── videotest.py              run this: a video file (results go to outputs/test_runs/)
├── src/
│   ├── lpr.py                the pipeline engine (all settings at the top)
│   ├── ocr_engine.py         plate OCR on ONNX Runtime + two-row plate handling
│   ├── awiros_worker.py      old Paddle OCR worker (OCR_BACKEND = "paddle")
│   └── ocr_image.py          Paddle OCR on a plate image / folder of crops
├── tools/
│   ├── export_jetson.py      build TensorRT engines ON the Jetson
│   ├── export_ocr_onnx.py    re-create models/plate_ocr.onnx from the Paddle weights
│   └── vehicle_test.py       vehicle classification only (annotated video)
├── deploy/lpr-gate.service   systemd service for the Jetson
├── config/
│   ├── en_dict.txt           OCR character dictionary
│   ├── bytetrack_lpr.yaml    plate tracker settings
│   └── known_plates.example.txt   fleet list template (copy to known_plates.txt)
├── models/                   best.pt, uvh26_vehicle.pt, plate_ocr.onnx + model.safetensors (Git LFS)
├── videos/                   input videos (not in git)
├── outputs/                  register/, evidence/, dataset/, test_runs/ (created on first run)
├── docs/                     JETSON.md, RETRAINING.md, ACCURACY_FIXES.md
├── tests/                    unit tests (no GPU or model weights needed)
└── requirements.txt, requirements-dev.txt, requirements-export.txt
```

The launchers in the top folder only set a few options (`SETTINGS`) and
then run `src/lpr.py`, so they always use the same pipeline.

## Setup (PC)

```bash
git lfs install
git clone https://github.com/gocool9748-sg/Automatic-License-plate-Detection.git
cd Automatic-License-plate-Detection
git lfs pull            # models/plate_ocr.onnx, models/model.safetensors

python -m venv venv
venv\Scripts\activate   # Windows  (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt
```

You also need the **UVH-26 vehicle model** (`uvh26_vehicle.pt`). It is not in
this repo; place it in `models/`.

`onnxruntime-gpu` uses the CUDA libraries that come with PyTorch. Without an
NVIDIA GPU, the OCR runs on the CPU, which is slow (about 1 s per plate).

For the **Jetson Orin Nano**, follow [docs/JETSON.md](docs/JETSON.md).

## Usage

**Main gate** - IP camera or USB camera, set with environment variables:

```bash
LPR_CAMERA="rtsp://user:pass@192.168.1.20:554/stream1" python gate.py
```

`LPR_HEADLESS=1` runs it without a window, and it stops cleanly with
Ctrl+C or `systemctl stop`. On the Jetson it runs as a service
(`deploy/lpr-gate.service`).

**Live webcam** - `CAMERA_INDEX` in `webcam.py`:

```bash
python webcam.py
```

**Video file** - set `VIDEO_PATH` in `videotest.py`. Each run writes to its
own folder, `outputs/test_runs/<video>_<time>/`, so tests never mix with
the real gate register:

```bash
python videotest.py
```

Keys: `q` / `Esc` quit · `r` reset tracked plates · `Space` pause (video only).

**Gate register and proof.** Every vehicle is logged once, with proof:

- `outputs/register/2026-11-12.csv` - one file per day, one row per vehicle:

  | date | time | plate | plate_type | vehicle | confidence | bus | in_fleet | plate_image | vehicle_image | video_time |
  |---|---|---|---|---|---|---|---|---|---|---|
  | 2026-11-12 | 08:12:43 | TN48BK2144 | COMMERCIAL | BUS | 99 | bus 88 | yes | evidence/2026-11-12/081243_TN48BK2144_plate.jpg | evidence/… | |

  `time` is when the vehicle was first seen. `bus` and `in_fleet` come from
  `config/known_plates.txt`. `video_time` is the position in the video (test
  runs only). A vehicle that comes back later (exit, next visit) is logged
  again after `REPEAT_LOG_AFTER` (5 min).
- `outputs/evidence/<date>/` - the sharpest plate crop and a vehicle snapshot
  with the plate boxed in green.
- `outputs/dataset/` - hard cases (low confidence, unreadable, two-row
  plates) to label for retraining: see [docs/RETRAINING.md](docs/RETRAINING.md).
- `outputs/results.log` - the same entries as plain CSV.

**Vehicle classification only**

```bash
python tools/vehicle_test.py
```

## Tests

The helpers in `src/lpr.py`, `src/ocr_engine.py` and `src/awiros_worker.py`
have unit tests that need no GPU or model weights. torch and ultralytics are
stubbed out:

```bash
pip install -r requirements-dev.txt   # pytest, opencv-python, numpy
python -m pytest                      # pytest.ini limits it to tests/
```

`tests/test_anpr_*.py` cover `anpr.py`: settings, stream reader (newest
frame only, reconnect), crop quality gate, voting, zone/line/direction,
parked vehicles, ID-switch joining, the event store (merging duplicates) and
the pipeline end to end with fake models.

The real pipeline is checked by running `videotest.py` on gate videos and
comparing the register with what really passed (see
[docs/ACCURACY_FIXES.md](docs/ACCURACY_FIXES.md)).

## Tuning

Main settings at the top of `src/lpr.py` (a launcher can override any of
them in its `SETTINGS`):

| Setting | Default | Effect |
| --- | --- | --- |
| `OCR_BACKEND` | `auto` | `onnx` (plate_ocr.onnx, default when present) or `paddle` (old worker) |
| `PREFER_EXPORTED_MODELS` | True | use `models/<name>.engine` (TensorRT) when it exists |
| `HEADLESS` | False | no window (gate service) |
| `READ_TWO_ROW_PLATES` | True | read two-row plates side by side when the whole plate fails |
| `YOLO_CONFIDENCE` | 0.25 | Minimum plate detection confidence |
| `VEHICLE_CONFIDENCE` | 0.25 | Minimum vehicle detection confidence |
| `MIN_VOTES` | 5 | Readings needed before a plate is shown as stable |
| `MIN_LOG_CONFIDENCE` | 70 | A vehicle is logged only if its plate reads average at least this |
| `WEAK_SUPPORT` | 10 | Vehicles with fewer supporting reads wait longer and give way to a strong look-alike |
| `REPEAT_LOG_AFTER` | 300 s | The same plate is logged again after this long |
| `PLATE_DETECT_GRAYSCALE` | True | Feed the plate detector a grayscale frame (finds yellow-on-yellow bus plates) |
| `HOME_STATE` | `TN` | A state code one character off is corrected to this |
| `CLUSTER_MAX_DIFF` | 1 | Plates this many characters apart are treated as the same vehicle |
| `YELLOW_BODY_IS_BUS` | True | A yellow vehicle the model calls TRUCK is logged as BUS (off in gate.py) |
| `SAVE_HARD_CASES` | True | Save difficult vehicles to outputs/dataset/ |

See [docs/ACCURACY_FIXES.md](docs/ACCURACY_FIXES.md) for what each accuracy
setting fixes. For the best results with a known fleet, copy
`config/known_plates.example.txt` to `config/known_plates.txt` and list
every fleet plate: readings 1-2 characters off are then corrected to the
right vehicle, and two fleet plates are never merged into one entry.
