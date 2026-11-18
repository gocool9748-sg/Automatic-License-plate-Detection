# Retraining on your own gate

The software tricks in `src/lpr.py` get the most out of the current models:
grayscale plate detection, layout-aware plate correction, per-vehicle
voting, row joining for two-row plates and the colour-aware banner filter.
To go further, the models must see your gate: your camera, your lighting
and your vehicles. The pipeline collects the data for this by itself.

## What is collected automatically

`SAVE_HARD_CASES = True` (on in `gate.py`) saves the plate crop and vehicle
snapshot of every difficult vehicle in `outputs/dataset/<kind>/<date>/`:

| Folder | What | Use it for |
|---|---|---|
| `low_confidence/` | logged, but the plate read below 85 % | OCR fine-tuning |
| `unreadable/` | the plate was seen but never read reliably | OCR fine-tuning, and checking the detector boxes |
| `two_row/` | logged two-row plates (bikes, autos, car rear plates) | OCR fine-tuning for two-row plates |

The file name holds the plate that was logged (or the best guess), so most
labels only need checking, not typing.

## 1. Plate detector (biggest win)

`models/best.pt` is a small YOLO (3 M parameters) trained on ordinary
bordered plates. It misses yellow-on-yellow bus plates in colour (hence the
grayscale workaround), and it has not been checked on two-row bike plates.

1. **Frames:** 1-2 weeks of gate footage. Take a frame every ~0.5 s
   while a vehicle is in view, covering day, night, rain, every vehicle
   type and every plate colour. 2,000-5,000 images is a good start.
2. **Labels:** draw a box around every readable plate, with one class,
   `license_plate`, in CVAT, Label Studio or Roboflow. Export as YOLO
   format.
3. **Train:** start from the current model or a fresh YOLO11:
   ```bash
   yolo detect train model=yolo11n.pt data=gate_plates.yaml imgsz=1280 epochs=100
   ```
   `yolo11s.pt` is more accurate and still fits the Orin Nano. Check the
   speed with `tools/export_jetson.py --benchmark`.
4. **Check before switching:** run both models on the same test videos
   (`python videotest.py`; each run writes its own
   `outputs/test_runs/<video>_<time>/register/`) and compare the registers
   against what really passed.
5. **Deploy:** copy the new `best.pt` to `models/`, then run
   `tools/export_jetson.py --force` on the Jetson. If the new model sees
   yellow bus plates in colour, try `PLATE_DETECT_GRAYSCALE = False`.

## 2. Plate OCR

The OCR (`models/model.safetensors` → `models/plate_ocr.onnx`) is a
PaddleOCR PP-OCRv5 recogniser. Fine-tune it with PaddleOCR's text
recognition training on your labelled crops:

1. Collect crops from `outputs/dataset/` and `outputs/evidence/`. A text
   file has one line per crop: `path<TAB>TN48AJ2072`. For two-row plates,
   write the plate as one line; the model learns to read it.
2. Fine-tune with the PaddleOCR recognition config for PP-OCRv5 (server),
   starting from the current weights, with `config/en_dict.txt` as the
   dictionary.
3. Convert the trained Paddle model to `model.safetensors`, or export it
   straight to ONNX with `tools/export_ocr_onnx.py`
   (`requirements-export.txt`), copy `plate_ocr.onnx` to the Jetson and
   delete `models/trt_cache/` so the TensorRT engine is rebuilt.

## 3. Vehicle model

UVH-26 (`models/uvh26_vehicle.pt`, YOLO11s) was trained on Indian traffic
and already separates hatchback / sedan / SUV / MUV / van / LCV / truck /
bus / minibus / tempo traveller / auto / two-wheeler / bicycle. Retrain it
only if a type is often wrong at your gate. Label vehicle boxes with the
same 14 class names and train like the plate detector, at `imgsz=640`.

## Measuring accuracy

Keep a handful of gate videos with a hand-written list of the plates that
really passed: your ground truth. After any change, run them through
`videotest.py` and count three things:

- **Missed:** a vehicle passed but is not in the register.
- **Wrong:** a vehicle was logged with a wrong plate.
- **Extra:** a duplicate entry, or a vehicle that never passed.

Only switch models when these numbers improve. The current results on the
sample videos are in [ACCURACY_FIXES.md](ACCURACY_FIXES.md).
